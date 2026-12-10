//! The checkpoint architectures the converter knows, keyed by the
//! `architectures[0]` of `config.json`.
//!
//! One entry per architecture of `model/arch.rs`, each ported from the
//! llama.cpp converter's model class (`conversion/*.py`, commit
//! `67107ac34f62882d8b53ea41ad68010ea635b9be`) that handles the same HF
//! class.

use super::cfg_err;
use crate::error::CucaError;

/// A checkpoint family the converter handles; one per engine architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ConvArch {
    /// `LlamaForCausalLM`, `MistralForCausalLM` (`LlamaModel`, Q/K rows
    /// permuted).
    Llama,
    /// `SmolLM3ForCausalLM`.
    Smollm3,
    /// `GraniteForCausalLM`.
    Granite,
    /// `Qwen2ForCausalLM`.
    Qwen2,
    /// `Qwen3ForCausalLM`.
    Qwen3,
    /// `Qwen3MoeForCausalLM`.
    Qwen3Moe,
    /// `Qwen3_5ForCausalLM`, `Qwen3_5ForConditionalGeneration`.
    Qwen35,
    /// `Qwen3_5MoeForCausalLM`, `Qwen3_5MoeForConditionalGeneration`.
    Qwen35Moe,
    /// `Qwen4MoeForCausalLM`, `Qwen4MoeForConditionalGeneration`
    /// (`Qwen4ExpTextModel`): the Qwen 3.5 MoE hybrid stack with gated
    /// residual streams, indexed sparse attention and one hashed n-gram layer;
    /// its own tensors are planned by [`super::qwen4`].
    Qwen4Exp,
    /// `Phi3ForCausalLM` (`Phi3MiniModel`).
    Phi3,
    /// `Gemma3ForCausalLM`, `Gemma3ForConditionalGeneration`.
    Gemma3,
    /// `Gemma4ForCausalLM`, `Gemma4ForConditionalGeneration`.
    Gemma4,
    /// `Gemma4AssistantForCausalLM`, the multi-token-prediction drafter.
    Gemma4Assistant,
    /// `Olmo2ForCausalLM`, `Olmo3ForCausalLM`.
    Olmo2,
    /// `OlmoeForCausalLM`.
    Olmoe,
    /// `Ernie4_5ForCausalLM`.
    Ernie4_5,
    /// `MuseGlimmerForConditionalGeneration` (`MuseGlimmerModel`).
    MuseGlimmer,
    /// `Mistral3ForConditionalGeneration` whose `text_config` is a
    /// `mistral4` model (`Mistral3Model.Mistral4Model` over
    /// `DeepseekV2Model`): multi-head latent attention and stacked experts.
    Mistral4,
    /// `Ministral3ForCausalLM`, and `Mistral3ForConditionalGeneration` whose
    /// `text_config` is a `ministral3` model (`Ministral3Model` over
    /// `LlamaModel`): Llama layers, YaRN with a log multiplier and the Llama 4
    /// query scaling.
    Mistral3,
    /// The Mistral Small 4 EAGLE drafter, published in Mistral's own format
    /// (`params.json`, `consolidated.safetensors`): [`ConvArch::from_config`]
    /// sees it as the `EagleMistralLarge3ForCausalLM` class of the config
    /// that [`super::eagle::config_from_params`] derives from `params.json`.
    Mistral4Eagle,
    /// `DeepseekV41ForCausalLM` (DeepSeek-V4.1-Flash): hyper-connections,
    /// compressed and indexed sparse attention, stacked MXFP4 experts and the
    /// Engram tables. Converted by `convert::deepseek41`, which does not use
    /// the generic tensor planner.
    Deepseek41,
}

impl ConvArch {
    /// The converter for an HF `architectures[0]` string.
    fn from_architecture(name: &str) -> Option<Self> {
        Some(match name {
            "LlamaForCausalLM" | "MistralForCausalLM" => Self::Llama,
            "SmolLM3ForCausalLM" => Self::Smollm3,
            "GraniteForCausalLM" => Self::Granite,
            "Qwen2ForCausalLM" => Self::Qwen2,
            "Qwen3ForCausalLM" => Self::Qwen3,
            "Qwen3MoeForCausalLM" => Self::Qwen3Moe,
            "Qwen3_5ForCausalLM" | "Qwen3_5ForConditionalGeneration" => Self::Qwen35,
            "Qwen3_5MoeForCausalLM" | "Qwen3_5MoeForConditionalGeneration" => Self::Qwen35Moe,
            "Qwen4MoeForCausalLM" | "Qwen4MoeForConditionalGeneration" => Self::Qwen4Exp,
            "Phi3ForCausalLM" => Self::Phi3,
            "Gemma3ForCausalLM" | "Gemma3ForConditionalGeneration" => Self::Gemma3,
            "Gemma4ForCausalLM" | "Gemma4ForConditionalGeneration" => Self::Gemma4,
            "Gemma4AssistantForCausalLM" => Self::Gemma4Assistant,
            "Olmo2ForCausalLM" | "Olmo3ForCausalLM" => Self::Olmo2,
            "OlmoeForCausalLM" => Self::Olmoe,
            "Ernie4_5ForCausalLM" | "Ernie4_5_ForCausalLM" => Self::Ernie4_5,
            "MuseGlimmerForConditionalGeneration" => Self::MuseGlimmer,
            "Ministral3ForCausalLM" => Self::Mistral3,
            "DeepseekV41ForCausalLM" => Self::Deepseek41,
            #[cfg(feature = "provider-local-drafters")]
            super::eagle::ARCHITECTURE => Self::Mistral4Eagle,
            _ => return None,
        })
    }

    /// The converter for `config.json`'s first architecture, or the error
    /// [`CucaError::Config`] naming the unsupported one.
    pub(crate) fn from_config(config: &serde_json::Value) -> Result<Self, CucaError> {
        let name = config
            .get("architectures")
            .and_then(|a| a.get(0))
            .and_then(|a| a.as_str())
            .ok_or_else(|| cfg_err("config.json has no `architectures` entry"))?;
        if name == "Mistral3ForConditionalGeneration" {
            // One class for several text models: the converter dispatches on
            // the text config's `model_type`.
            let text = config.get("text_config").unwrap_or(config);
            return match text.get("model_type").and_then(|t| t.as_str()) {
                Some("mistral4") => Ok(Self::Mistral4),
                // Mistral Small 3.1/3.2 and Magistral 2509: llama.cpp's
                // converter writes `mistral3` for them too (the published
                // GGUFs, converted in Mistral format, say `llama`; the engine
                // runs both identically).
                Some("ministral3" | "mistral") => Ok(Self::Mistral3),
                other => Err(cfg_err(format!(
                    "`Mistral3ForConditionalGeneration` with text model `{}` is not supported (only `mistral4`, `ministral3` and `mistral`)",
                    other.unwrap_or("unknown")
                ))),
            };
        }
        Self::from_architecture(name).ok_or_else(|| {
            cfg_err(format!(
                "architecture `{name}` has no checkpoint converter; convert it to GGUF with llama.cpp"
            ))
        })
    }

    /// The GGUF `general.architecture` (and metadata key prefix).
    pub(crate) fn gguf_name(self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Smollm3 => "smollm3",
            Self::Granite => "granite",
            Self::Qwen2 => "qwen2",
            Self::Qwen3 => "qwen3",
            Self::Qwen3Moe => "qwen3moe",
            Self::Qwen35 => "qwen35",
            Self::Qwen35Moe => "qwen35moe",
            Self::Qwen4Exp => "qwen4exp",
            Self::Phi3 => "phi3",
            Self::Gemma3 => "gemma3",
            Self::Gemma4 => "gemma4",
            Self::Gemma4Assistant => "gemma4-assistant",
            Self::Olmo2 => "olmo2",
            Self::Olmoe => "olmoe",
            Self::Ernie4_5 => "ernie4_5",
            Self::MuseGlimmer => "muse-glimmer",
            Self::Mistral4 => "mistral4",
            Self::Mistral3 => "mistral3",
            Self::Mistral4Eagle => "mistral4-eagle",
            Self::Deepseek41 => "deepseek41",
        }
    }

    /// Llama-family models whose Q/K rows the converter permutes into
    /// adjacent pairs (`LlamaModel.undo_permute`).
    pub(crate) fn permutes_qk(self) -> bool {
        matches!(
            self,
            Self::Llama | Self::Smollm3 | Self::Granite | Self::MuseGlimmer | Self::Mistral3
        )
    }

    /// Checkpoints whose `*layernorm.weight` tensors are offsets from 1
    /// (`x * (1 + w)`): the GGUF holds `1 + w`. The final `norm.weight` of
    /// these models is a plain multiplier.
    pub(crate) fn shifts_layernorms(self) -> bool {
        self == Self::MuseGlimmer
    }

    /// The Gemma family (Gemma 3's `norm.weight` offset is
    /// [`ConvArch::norm_shift`]).
    pub(crate) fn is_gemma(self) -> bool {
        matches!(self, Self::Gemma3 | Self::Gemma4 | Self::Gemma4Assistant)
    }

    /// Added to every tensor whose name ends in `norm.weight`: Gemma 3
    /// store `w` and compute `x * (1 + w)`, so the GGUF holds `1 + w`.
    /// Gemma 4 and every other family store the multiplier itself.
    /// (Qwen 3.5's shift applies to all norms but one and is its own rule.)
    pub(crate) fn norm_shift(self) -> f32 {
        match self {
            Self::Gemma3 => 1.0,
            _ => 0.0,
        }
    }

    /// Whether the checkpoint's FFN is a mixture of experts.
    pub(crate) fn is_moe(self) -> bool {
        matches!(
            self,
            Self::Qwen3Moe | Self::Qwen35Moe | Self::Qwen4Exp | Self::Olmoe
        )
    }

    /// The hybrid gated delta-net family (Qwen 3.5 and Qwen4).
    pub(crate) fn is_qwen_hybrid(self) -> bool {
        matches!(self, Self::Qwen35 | Self::Qwen35Moe | Self::Qwen4Exp)
    }
}

/// Whether `config` is a DeepSeek-V4.1 checkpoint.
pub(crate) fn is_deepseek41(config: &serde_json::Value) -> bool {
    matches!(ConvArch::from_config(config), Ok(ConvArch::Deepseek41))
}

/// Refuses a checkpoint family whose cargo feature this build lacks, before
/// anything of it is downloaded or converted.
pub(crate) fn check_compiled(arch: ConvArch) -> Result<(), CucaError> {
    #[cfg(not(feature = "provider-local-deepseek41"))]
    if arch == ConvArch::Deepseek41 {
        return Err(crate::provider::local::feature_off(
            "converting a DeepSeek-V4.1 checkpoint",
            "provider-local-deepseek41",
        ));
    }
    #[cfg(not(feature = "provider-local-qwen4"))]
    if arch == ConvArch::Qwen4Exp {
        return Err(crate::provider::local::feature_off(
            "converting a Qwen4 checkpoint",
            "provider-local-qwen4",
        ));
    }
    let _ = arch;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::local::model::arch::Arch;

    /// A checkpoint family whose feature is off is refused by name; the
    /// others pass.
    #[test]
    #[cfg(not(all(
        feature = "provider-local-deepseek41",
        feature = "provider-local-qwen4"
    )))]
    fn a_compiled_out_checkpoint_family_is_refused_by_name() {
        #[cfg(not(feature = "provider-local-deepseek41"))]
        let off = (ConvArch::Deepseek41, "provider-local-deepseek41");
        #[cfg(feature = "provider-local-deepseek41")]
        let off = (ConvArch::Qwen4Exp, "provider-local-qwen4");
        let msg = check_compiled(off.0).unwrap_err().to_string();
        assert!(
            msg.contains(&format!("requires the `{}` cargo feature", off.1)),
            "{msg}"
        );
        assert!(check_compiled(ConvArch::Llama).is_ok());
    }

    #[test]
    fn every_converter_names_an_engine_architecture() {
        let all = [
            ConvArch::Llama,
            ConvArch::Smollm3,
            ConvArch::Granite,
            ConvArch::Qwen2,
            ConvArch::Qwen3,
            ConvArch::Qwen3Moe,
            ConvArch::Qwen35,
            ConvArch::Qwen35Moe,
            ConvArch::Qwen4Exp,
            ConvArch::Phi3,
            ConvArch::Gemma3,
            ConvArch::Gemma4,
            ConvArch::Gemma4Assistant,
            ConvArch::Olmo2,
            ConvArch::Olmoe,
            ConvArch::Ernie4_5,
            ConvArch::MuseGlimmer,
            ConvArch::Mistral4,
            ConvArch::Mistral3,
            ConvArch::Mistral4Eagle,
            ConvArch::Deepseek41,
        ];
        for conv in all {
            #[cfg(not(all(
                feature = "provider-local-deepseek41",
                feature = "provider-local-qwen4"
            )))]
            if crate::provider::local::model::arch::missing_feature(conv.gguf_name()).is_some() {
                continue;
            }
            assert!(Arch::from_name(conv.gguf_name()).is_ok(), "{conv:?}");
        }
        for arch in Arch::ALL {
            assert!(all.iter().any(|c| c.gguf_name() == arch.name()), "{arch:?}");
        }
    }

    #[test]
    fn mistral_checkpoints_dispatch_on_the_text_model() {
        let class = |text: &str| {
            serde_json::json!({
                "architectures": ["Mistral3ForConditionalGeneration"],
                "text_config": {"model_type": text}
            })
        };
        assert_eq!(
            ConvArch::from_config(&class("mistral4")).unwrap(),
            ConvArch::Mistral4
        );
        assert_eq!(
            ConvArch::from_config(&class("ministral3")).unwrap(),
            ConvArch::Mistral3
        );
        assert_eq!(
            ConvArch::from_config(&class("mistral")).unwrap(),
            ConvArch::Mistral3
        );
        let err = ConvArch::from_config(&class("pixtral"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("`pixtral`"), "{err}");
        assert_eq!(
            ConvArch::from_config(&serde_json::json!({"architectures": ["Ministral3ForCausalLM"]}))
                .unwrap(),
            ConvArch::Mistral3
        );
        assert_eq!(
            ConvArch::from_config(&serde_json::json!({"architectures": ["MistralForCausalLM"]}))
                .unwrap(),
            ConvArch::Llama
        );
    }

    #[test]
    fn unknown_architectures_are_named() {
        for class in [
            "MixtralForCausalLM",
            "Gemma2ForCausalLM",
            "GraniteMoeForCausalLM",
        ] {
            let cfg = serde_json::json!({"architectures": [class]});
            let err = ConvArch::from_config(&cfg).unwrap_err().to_string();
            assert!(
                err.contains(&format!("`{class}`")) && err.contains("llama.cpp"),
                "{err}"
            );
        }
        assert!(ConvArch::from_config(&serde_json::json!({})).is_err());
    }
}
