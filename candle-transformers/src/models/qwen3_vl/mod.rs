#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use candle::{DType, Device, DeviceLocation, IndexOp, Result, Tensor, D};
use candle_nn::VarBuilder;
use std::collections::HashMap;
use std::sync::Mutex;
use text::Qwen3VLTextModel;
use vision::Qwen3VLVisionModel;

pub mod config;
mod conv3d_temporal_2;
mod text;
mod vision;

pub use config::Config;

use crate::models::deepseek2::NonZeroOp;

type PrefillMaskCache = Mutex<HashMap<(usize, usize, usize, DType, DeviceLocation), Tensor>>;

fn validate_visual_spans(
    spans: &[Vec<(usize, usize)>],
    batch_size: usize,
    seq_len: usize,
    modality: &str,
) -> Result<usize> {
    if spans.len() > batch_size {
        candle::bail!(
            "{modality} span batch count {} exceeds input batch size {batch_size}",
            spans.len()
        );
    }
    let mut total = 0usize;
    for (batch, batch_spans) in spans.iter().enumerate() {
        for &(start, end) in batch_spans {
            if start > end || end > seq_len {
                candle::bail!(
                    "invalid {modality} span ({start}, {end}) for batch {batch} with sequence length {seq_len}"
                );
            }
            total = total
                .checked_add(end - start)
                .ok_or_else(|| candle::Error::msg(format!("{modality} span length overflow")))?;
        }
    }
    Ok(total)
}

pub struct Qwen3VLModel {
    text: Qwen3VLTextModel,
    vision: Qwen3VLVisionModel,
    prefill_mask_cache: PrefillMaskCache,
}

impl Qwen3VLModel {
    pub fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let vision = Qwen3VLVisionModel::new(&cfg.vision_config, vb.pp("model").pp("visual"))?;
        let text = Qwen3VLTextModel::new(&cfg.text_config, vb.clone())?;
        Ok(Self {
            text,
            vision,
            prefill_mask_cache: Mutex::new(HashMap::new()),
        })
    }

    /// Clear all decoder state between independent image/text episodes.
    /// Reusing K/V from a previous frame silently contaminates the next answer.
    pub fn reset_kv_cache(&self) {
        self.text.reset_kv_cache();
    }

    fn prepare_decoder_attention_mask(
        &self,
        b_size: usize,
        tgt_len: usize,
        seqlen_offset: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor> {
        let key = (b_size, tgt_len, seqlen_offset, dtype, device.location());
        if tgt_len > 1 {
            if let Some(mask) = self
                .prefill_mask_cache
                .lock()
                .expect("mask cache lock")
                .get(&key)
            {
                return Ok(mask.clone());
            }
        }
        let mask: Vec<_> = (0..tgt_len)
            .flat_map(|i| (0..tgt_len).map(move |j| if i < j { f32::NEG_INFINITY } else { 0f32 }))
            .collect();
        let mask = Tensor::from_slice(&mask, (tgt_len, tgt_len), device)?;
        let mask = if seqlen_offset > 0 {
            let mask0 = Tensor::zeros((tgt_len, seqlen_offset), DType::F32, device)?;
            Tensor::cat(&[&mask0, &mask], D::Minus1)?
        } else {
            mask
        };
        let mask = mask
            .expand((
                b_size,
                self.text.num_attn_heads,
                tgt_len,
                tgt_len + seqlen_offset,
            ))?
            .to_dtype(dtype)?;
        if tgt_len > 1 {
            let mut cache = self.prefill_mask_cache.lock().expect("mask cache lock");
            if cache.len() >= 8 {
                cache.clear();
            }
            cache.insert(key, mask.clone());
        }
        Ok(mask)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        pixel_values_videos: Option<Tensor>,
        image_grid_thw: Option<Tensor>,
        video_grid_thw: Option<Tensor>,
        seqlens: Vec<usize>,
        continuous_img_pad: Vec<Vec<(usize, usize)>>,
        continuous_vid_pad: Vec<Vec<(usize, usize)>>,
        seqlen_offsets: &[usize],
    ) -> Result<Tensor> {
        let (bs, seqlen) = input_ids.dims2()?;
        if seqlen_offsets.is_empty() {
            candle::bail!("seqlen_offsets must not be empty");
        }
        if seqlens.is_empty() {
            candle::bail!("seqlens must not be empty");
        }
        // Prefill is causal too. Without this mask, later tokens influence the
        // hidden states whose K/V are cached for every subsequent decode step.
        let attention_mask = Some(self.prepare_decoder_attention_mask(
            bs,
            seqlen,
            seqlen_offsets[0],
            self.text.dtype,
            input_ids.device(),
        )?);

        let mut input_embeds = self.text.embed_tokens(input_ids)?;
        let (batch_size, seq_len, hidden_dim) = input_embeds.dims3()?;
        let device = input_embeds.device().clone();

        let mut image_mask_opt: Option<Tensor> = None;
        let mut video_mask_opt: Option<Tensor> = None;
        let mut deepstack_image_opt: Option<Vec<Tensor>> = None;
        let mut deepstack_video_opt: Option<Vec<Tensor>> = None;

        if let Some(pixel_values) = &pixel_values {
            let Some(image_grid_thw_ref) = image_grid_thw.as_ref() else {
                candle::bail!("pixel_values require image_grid_thw");
            };
            let total_expected =
                validate_visual_spans(&continuous_img_pad, batch_size, seq_len, "image")?;
            let mut pixel_values = pixel_values.clone();
            let dims = pixel_values.dims();
            if dims.len() == 3 {
                pixel_values = pixel_values.reshape((dims[0] * dims[1], dims[2]))?;
            }
            let (image_embeds, deepstack_image_embeds) =
                self.vision.forward(&pixel_values, image_grid_thw_ref)?;
            let image_embeds = image_embeds.to_device(&device)?.to_dtype(self.text.dtype)?;
            let mut deepstack_image_embeds = deepstack_image_embeds
                .into_iter()
                .map(|t| t.to_device(&device)?.to_dtype(self.text.dtype))
                .collect::<Result<Vec<_>>>()?;

            let mut offset = 0usize;
            let mut image_mask =
                Tensor::zeros((batch_size, seq_len), DType::F32, input_ids.device())?;
            if image_embeds.dim(0)? != total_expected {
                candle::bail!(
                    "Image embedding length {} does not match placeholder tokens {}",
                    image_embeds.dim(0)?,
                    total_expected
                );
            }

            for (batch, spans) in continuous_img_pad.iter().enumerate() {
                for &(start, end) in spans {
                    let len = end - start;
                    let chunk = image_embeds.narrow(0, offset, len)?;
                    offset += len;
                    input_embeds = input_embeds.slice_assign(
                        &[batch..batch + 1, start..end, 0..hidden_dim],
                        &chunk.unsqueeze(0)?,
                    )?;
                    let ones = Tensor::ones((1, len), DType::F32, input_ids.device())?;
                    image_mask = image_mask.slice_assign(&[batch..batch + 1, start..end], &ones)?;
                }
            }
            image_mask_opt = Some(image_mask.to_dtype(DType::U8)?);
            deepstack_image_opt = Some(std::mem::take(&mut deepstack_image_embeds));
        }

        if let Some(pixel_values_videos) = &pixel_values_videos {
            let Some(video_grid_thw_ref) = video_grid_thw.as_ref() else {
                candle::bail!("pixel_values_videos require video_grid_thw");
            };
            let total_expected =
                validate_visual_spans(&continuous_vid_pad, batch_size, seq_len, "video")?;
            let mut pixel_values = pixel_values_videos.clone();
            let dims = pixel_values.dims();
            if dims.len() == 3 {
                pixel_values = pixel_values.reshape((dims[0] * dims[1], dims[2]))?;
            }
            let (video_embeds, deepstack_video_embeds) =
                self.vision.forward(&pixel_values, video_grid_thw_ref)?;
            let video_embeds = video_embeds.to_device(&device)?.to_dtype(self.text.dtype)?;
            let mut deepstack_video_embeds = deepstack_video_embeds
                .into_iter()
                .map(|t| t.to_device(&device)?.to_dtype(self.text.dtype))
                .collect::<Result<Vec<_>>>()?;

            let mut offset = 0usize;
            let mut video_mask =
                Tensor::zeros((batch_size, seq_len), DType::F32, input_ids.device())?;
            if video_embeds.dim(0)? != total_expected {
                candle::bail!(
                    "Video embedding length {} does not match placeholder tokens {}",
                    video_embeds.dim(0)?,
                    total_expected
                );
            }

            for (batch, spans) in continuous_vid_pad.iter().enumerate() {
                for &(start, end) in spans {
                    let len = end - start;
                    let chunk = video_embeds.narrow(0, offset, len)?;
                    offset += len;
                    input_embeds = input_embeds.slice_assign(
                        &[batch..batch + 1, start..end, 0..hidden_dim],
                        &chunk.unsqueeze(0)?,
                    )?;
                    let ones = Tensor::ones((1, len), DType::F32, input_ids.device())?;
                    video_mask = video_mask.slice_assign(&[batch..batch + 1, start..end], &ones)?;
                }
            }
            video_mask_opt = Some(video_mask.to_dtype(DType::U8)?);
            deepstack_video_opt = Some(std::mem::take(&mut deepstack_video_embeds));
        }

        let (visual_pos_masks, deepstack_visual_embeds) = match (
            image_mask_opt,
            deepstack_image_opt,
            video_mask_opt,
            deepstack_video_opt,
        ) {
            (Some(image_mask), Some(image_deepstack), Some(video_mask), Some(video_deepstack)) => {
                let combined =
                    (image_mask.to_dtype(DType::F32)? + video_mask.to_dtype(DType::F32)?)?;
                let visual_mask = combined.gt(0f32)?.to_dtype(DType::U8)?;
                let visual_indices = visual_mask.flatten_all()?.nonzero()?.squeeze(1)?;
                let visual_indices_vec = visual_indices.to_vec1::<i64>()?;

                let image_flat = image_mask
                    .flatten_all()?
                    .to_dtype(DType::U8)?
                    .to_vec1::<u8>()?;
                let num_visual = visual_indices_vec.len();
                if image_deepstack.len() != video_deepstack.len() {
                    candle::bail!(
                        "DeepStack image layers ({}) do not match video layers ({})",
                        image_deepstack.len(),
                        video_deepstack.len()
                    );
                }
                let mut combined_layers = Vec::with_capacity(image_deepstack.len());
                for (img_layer, vid_layer) in image_deepstack.iter().zip(video_deepstack.iter()) {
                    let mut rows = Vec::with_capacity(num_visual);
                    let mut img_offset = 0usize;
                    let mut vid_offset = 0usize;
                    for &idx in &visual_indices_vec {
                        let idx = idx as usize;
                        if image_flat[idx] != 0 {
                            rows.push(img_layer.i(img_offset)?);
                            img_offset += 1;
                        } else {
                            rows.push(vid_layer.i(vid_offset)?);
                            vid_offset += 1;
                        }
                    }
                    if img_offset != img_layer.dim(0)? || vid_offset != vid_layer.dim(0)? {
                        candle::bail!(
                                "DeepStack feature alignment failed for images ({}/{}) or videos ({}/{})",
                                img_offset,
                                img_layer.dim(0)?,
                                vid_offset,
                                vid_layer.dim(0)?
                            );
                    }
                    let row_refs: Vec<&Tensor> = rows.iter().collect();
                    combined_layers.push(Tensor::stack(&row_refs, 0)?);
                }
                (Some(visual_mask), Some(combined_layers))
            }
            (Some(image_mask), Some(image_deepstack), _, _) => {
                (Some(image_mask), Some(image_deepstack))
            }
            (_, _, Some(video_mask), Some(video_deepstack)) => {
                (Some(video_mask), Some(video_deepstack))
            }
            _ => (None, None),
        };

        let out = self.text.forward_embeds(
            input_embeds,
            attention_mask.as_ref(),
            seqlen_offsets,
            visual_pos_masks.as_ref(),
            deepstack_visual_embeds.as_deref(),
        )?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_nn::Activation;
    use config::{TextConfig, VisionConfig};

    fn tiny_config() -> Config {
        Config {
            text_config: TextConfig {
                head_dim: 4,
                vocab_size: 16,
                hidden_size: 8,
                intermediate_size: 16,
                num_hidden_layers: 1,
                num_attention_heads: 2,
                num_key_value_heads: 1,
                hidden_act: Activation::Silu,
                max_position_embeddings: 8,
                rms_norm_eps: 1e-6,
                tie_word_embeddings: true,
                rope_theta: 10_000.0,
                sliding_window: None,
            },
            vision_config: VisionConfig {
                depth: 1,
                hidden_size: 8,
                out_hidden_size: 8,
                hidden_act: Activation::Gelu,
                intermediate_size: 16,
                num_heads: 2,
                in_chans: 3,
                patch_size: 2,
                spatial_merge_size: 2,
                temporal_patch_size: 2,
                num_position_embeddings: 16,
                deepstack_visual_indexes: Vec::new(),
            },
            image_token_id: 14,
            video_token_id: 15,
            vision_start_token_id: 12,
            vision_end_token_id: 13,
        }
    }

    #[test]
    fn empty_offsets_and_seqlens_are_rejected_without_panicking() {
        let device = Device::Cpu;
        let model =
            Qwen3VLModel::new(&tiny_config(), VarBuilder::zeros(DType::F32, &device)).unwrap();
        let input_ids = Tensor::new(&[[1u32, 2]], &device).unwrap();
        let empty_offsets = model.forward(
            &input_ids,
            None,
            None,
            None,
            None,
            vec![2],
            vec![],
            vec![],
            &[],
        );
        let error = empty_offsets.expect_err("empty offsets must be rejected");
        assert!(error
            .to_string()
            .contains("seqlen_offsets must not be empty"));

        let empty_seqlens = model.forward(
            &input_ids,
            None,
            None,
            None,
            None,
            vec![],
            vec![],
            vec![],
            &[0],
        );
        let error = empty_seqlens.expect_err("empty sequence lengths must be rejected");
        assert!(error.to_string().contains("seqlens must not be empty"));
    }

    #[test]
    fn reversed_and_out_of_range_image_spans_are_rejected() {
        let device = Device::Cpu;
        let model =
            Qwen3VLModel::new(&tiny_config(), VarBuilder::zeros(DType::F32, &device)).unwrap();
        let input_ids = Tensor::new(&[[1u32, 2]], &device).unwrap();
        let pixels = Tensor::zeros((1, 2), DType::F32, &device).unwrap();
        let grid = Tensor::new(&[[1u32, 1, 1]], &device).unwrap();
        for spans in [vec![(1, 0)], vec![(0, 3)]] {
            let result = model.forward(
                &input_ids,
                Some(pixels.clone()),
                None,
                Some(grid.clone()),
                None,
                vec![2],
                vec![spans],
                vec![],
                &[0],
            );
            let error = result.expect_err("invalid image span must be rejected");
            assert!(error.to_string().contains("invalid image span"));
        }
    }

    #[test]
    fn reversed_and_out_of_range_video_spans_are_rejected() {
        let device = Device::Cpu;
        let model =
            Qwen3VLModel::new(&tiny_config(), VarBuilder::zeros(DType::F32, &device)).unwrap();
        let input_ids = Tensor::new(&[[1u32, 2]], &device).unwrap();
        let pixels = Tensor::zeros((1, 2), DType::F32, &device).unwrap();
        let grid = Tensor::new(&[[1u32, 1, 1]], &device).unwrap();
        for spans in [vec![(1, 0)], vec![(0, 3)]] {
            let result = model.forward(
                &input_ids,
                None,
                Some(pixels.clone()),
                None,
                Some(grid.clone()),
                vec![2],
                vec![],
                vec![spans],
                &[0],
            );
            let error = result.expect_err("invalid video span must be rejected");
            assert!(error.to_string().contains("invalid video span"));
        }
    }

    #[test]
    fn visual_span_batch_count_is_validated() {
        let error = validate_visual_spans(&[vec![], vec![]], 1, 2, "image")
            .expect_err("excess span batches must be rejected");
        assert!(error.to_string().contains("exceeds input batch size"));
        assert_eq!(
            validate_visual_spans(&[vec![(0, 2), (2, 2)]], 1, 2, "image").unwrap(),
            2
        );
    }

    #[test]
    fn invalid_attention_configs_are_rejected() {
        let device = Device::Cpu;
        type InvalidConfigCase<'a> = (&'a str, fn(&mut TextConfig));
        let cases: [InvalidConfigCase<'_>; 4] = [
            ("num_attention_heads must be greater than zero", |cfg| {
                cfg.num_attention_heads = 0;
            }),
            ("num_key_value_heads must be greater than zero", |cfg| {
                cfg.num_key_value_heads = 0;
            }),
            ("head_dim must be greater than zero", |cfg| {
                cfg.head_dim = 0;
            }),
            ("must be divisible", |cfg| {
                cfg.num_attention_heads = 3;
                cfg.num_key_value_heads = 2;
            }),
        ];
        for (expected, invalidate) in cases {
            let mut config = tiny_config();
            invalidate(&mut config.text_config);
            let result = Qwen3VLModel::new(&config, VarBuilder::zeros(DType::F32, &device));
            let error = match result {
                Ok(_) => panic!("invalid configuration was accepted: {expected}"),
                Err(error) => error,
            };
            assert!(
                error.to_string().contains(expected),
                "unexpected error: {error}"
            );
        }
    }

    #[test]
    fn prefill_mask_blocks_future_and_preserves_cached_history() -> Result<()> {
        let device = Device::Cpu;
        let model = Qwen3VLModel::new(&tiny_config(), VarBuilder::zeros(DType::F32, &device))?;
        let offset = 2;
        let mask = model.prepare_decoder_attention_mask(1, 3, offset, DType::F32, &device)?;
        let values = mask.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(mask.dims(), &[1, 2, 3, 5]);
        for head in 0..2 {
            for i in 0..3 {
                for j in 0..5 {
                    let value = values[(head * 3 + i) * 5 + j];
                    if j >= offset && j - offset > i {
                        assert!(value.is_infinite() && value.is_sign_negative());
                    } else {
                        assert_eq!(value, 0.0);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn prefill_mask_cache_is_keyed_bounded_and_skips_decode_steps() -> Result<()> {
        let device = Device::Cpu;
        let model = Qwen3VLModel::new(&tiny_config(), VarBuilder::zeros(DType::F32, &device))?;
        model.prepare_decoder_attention_mask(1, 3, 2, DType::F32, &device)?;
        model.prepare_decoder_attention_mask(1, 3, 2, DType::F32, &device)?;
        assert_eq!(model.prefill_mask_cache.lock().unwrap().len(), 1);
        model.prepare_decoder_attention_mask(1, 1, 3, DType::F32, &device)?;
        assert_eq!(model.prefill_mask_cache.lock().unwrap().len(), 1);

        for batch in 1..=10 {
            let mask = model.prepare_decoder_attention_mask(batch, 3, 2, DType::F32, &device)?;
            assert_eq!(mask.dims(), &[batch, 2, 3, 5]);
        }
        assert!(model.prefill_mask_cache.lock().unwrap().len() <= 8);
        Ok(())
    }
}
