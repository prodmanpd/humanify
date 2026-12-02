//! LiteLLM proxy preset. A proxy serves the model aliases its operator
//! configured, so there is no default model: without `--model`, humanify uses
//! the proxy's only chat model. The proxy's `/model/info` also says whether an
//! alias takes `response_format` json_schema or tool calls, and the JSON ladder
//! skips what it does not.

use std::path::PathBuf;
use std::time::Duration;

use serde_json::Value;

use crate::cli::preset::{
    env_api_key, run_preset_with_hints, ModelHints, PresetArgs, PresetDefaults, ProviderKind,
};
use crate::llm::{GetError, HttpClient};

pub const DEFAULTS: PresetDefaults = PresetDefaults {
    name: "litellm",
    base_url: "http://localhost:4000/v1",
    // Resolved per proxy at startup; see `choose_model`.
    model: "",
    api_key_env: "LITELLM_API_KEY",
    provider_kind: ProviderKind::OpenAICompat,
    // The proxy may route to self-hosted backends as slow as Ollama, so use
    // LiteLLM's own default request timeout rather than the hosted-API budget.
    timeout_seconds: 600,
};

pub struct Args {
    pub input: String,
    pub output: Option<PathBuf>,
    pub model: Option<String>,
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub context_size: Option<usize>,
    pub json_mode: Option<String>,
    pub verbose: bool,
    pub progress: bool,
    pub timeout_seconds: Option<u64>,
}

impl From<Args> for PresetArgs {
    fn from(a: Args) -> Self {
        PresetArgs {
            input: a.input,
            output: a.output,
            model: a.model,
            api_key: a.api_key,
            base_url: a.base_url,
            context_size: a.context_size,
            json_mode: a.json_mode,
            verbose: a.verbose,
            progress: a.progress,
            timeout_seconds: a.timeout_seconds,
        }
    }
}

/// One chat alias the proxy serves.
#[derive(Clone, Debug, PartialEq)]
pub struct ProxyModel {
    pub id: String,
    pub supports_response_schema: Option<bool>,
    pub supports_function_calling: Option<bool>,
}

/// The chat aliases of a `/model/info` answer, sorted, each listed once.
pub fn parse_model_info(value: &Value) -> Vec<ProxyModel> {
    let mut models: Vec<ProxyModel> = value["data"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|entry| entry["model_info"]["mode"].as_str().unwrap_or("chat") == "chat")
        .filter_map(|entry| {
            Some(ProxyModel {
                id: entry["model_name"]
                    .as_str()
                    .filter(|id| !id.is_empty())?
                    .to_string(),
                supports_response_schema: entry["model_info"]["supports_response_schema"].as_bool(),
                supports_function_calling: entry["model_info"]["supports_function_calling"]
                    .as_bool(),
            })
        })
        .collect();
    models.sort_by(|a, b| a.id.cmp(&b.id));
    models.dedup_by(|a, b| a.id == b.id);
    models
}

/// Lists the proxy's chat models. A virtual key that may not read
/// `/model/info` (401/403), or an older proxy (404), gets the ids alone from
/// `/v1/models`.
pub async fn discover(
    client: &HttpClient,
    base_url: &str,
    api_key: Option<&str>,
) -> Result<Vec<ProxyModel>, GetError> {
    let root = base_url.trim_end_matches('/').trim_end_matches("/v1");
    match client
        .get_json(&format!("{root}/model/info"), api_key)
        .await
    {
        Ok(value) => Ok(parse_model_info(&value)),
        Err(e) if matches!(e.status, Some(401 | 403 | 404)) => {
            let value = client
                .get_json(&format!("{root}/v1/models"), api_key)
                .await?;
            let mut ids: Vec<String> = value["data"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|m| m["id"].as_str().map(str::to_string))
                .collect();
            ids.sort();
            ids.dedup();
            Ok(ids
                .into_iter()
                .map(|id| ProxyModel {
                    id,
                    supports_response_schema: None,
                    supports_function_calling: None,
                })
                .collect())
        }
        Err(e) => Err(e),
    }
}

/// Picks the model for the run: `--model` if given, else the proxy's only
/// chat model. The model's features become hints for the JSON ladder.
pub fn choose_model(
    requested: Option<&str>,
    listed: Result<&[ProxyModel], &str>,
    base_url: &str,
) -> Result<(String, ModelHints), String> {
    let hints = |m: &ProxyModel, discovered| ModelHints {
        response_schema: m.supports_response_schema,
        tool_calls: m.supports_function_calling,
        discovered,
    };
    match (requested, listed) {
        (Some(model), listed) => {
            let found = listed.ok().and_then(|ms| ms.iter().find(|m| m.id == model));
            Ok((
                model.to_string(),
                found.map_or_else(ModelHints::default, |m| hints(m, false)),
            ))
        }
        (None, Ok([only])) => Ok((only.id.clone(), hints(only, true))),
        (None, Ok(models)) => {
            let names: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
            Err(format!(
                "pass --model; the LiteLLM proxy at {base_url} serves: {}",
                names.join(", ")
            ))
        }
        (None, Err(e)) => Err(format!(
            "pass --model: could not list the models of the LiteLLM proxy at {base_url}: {e}"
        )),
    }
}

pub fn run(args: Args) -> i32 {
    let args: PresetArgs = args.into();
    let base_url = args
        .base_url
        .clone()
        .unwrap_or_else(|| DEFAULTS.base_url.to_string());
    let api_key = args
        .api_key
        .clone()
        .or_else(|| env_api_key(DEFAULTS.api_key_env));

    let listed = match tokio::runtime::Runtime::new() {
        Ok(rt) => rt
            .block_on(discover(
                &HttpClient::with_timeout(Duration::from_secs(10)),
                &base_url,
                api_key.as_deref(),
            ))
            .map_err(|e| e.to_string()),
        Err(e) => Err(e.to_string()),
    };

    match choose_model(
        args.model.as_deref(),
        listed.as_deref().map_err(String::as_str),
        &base_url,
    ) {
        Ok((model, hints)) => run_preset_with_hints(
            PresetArgs {
                model: Some(model),
                ..args
            },
            DEFAULTS,
            hints,
        ),
        Err(msg) => {
            eprintln!("humanify: {msg}");
            64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn model(id: &str, schema: Option<bool>, tools: Option<bool>) -> ProxyModel {
        ProxyModel {
            id: id.to_string(),
            supports_response_schema: schema,
            supports_function_calling: tools,
        }
    }

    #[test]
    fn litellm_defaults_constants() {
        assert_eq!(DEFAULTS.base_url, "http://localhost:4000/v1");
        assert_eq!(DEFAULTS.api_key_env, "LITELLM_API_KEY");
        assert!(matches!(DEFAULTS.provider_kind, ProviderKind::OpenAICompat));
    }

    #[test]
    fn model_info_lists_chat_aliases_with_their_features() {
        let info = json!({ "data": [
            { "model_name": "gpt-4.1-mini", "model_info": { "mode": "chat", "supports_response_schema": true, "supports_function_calling": true } },
            { "model_name": "gpt-4.1-mini", "model_info": { "mode": "chat" } },
            { "model_name": "emb-small", "model_info": { "mode": "embedding" } },
            { "model_name": "local-llama", "model_info": { "supports_response_schema": false } },
            { "model_name": "" }
        ] });
        assert_eq!(
            parse_model_info(&info),
            vec![
                model("gpt-4.1-mini", Some(true), Some(true)),
                model("local-llama", Some(false), None),
            ]
        );
    }

    #[test]
    fn requested_model_takes_its_features_from_the_proxy() {
        let models = [model("a", Some(false), Some(true))];
        let (picked, hints) = choose_model(Some("a"), Ok(&models), "u").unwrap();
        assert_eq!(picked, "a");
        assert_eq!(
            (hints.response_schema, hints.tool_calls, hints.discovered),
            (Some(false), Some(true), false)
        );
        assert_eq!(
            choose_model(Some("b"), Err("down"), "u").unwrap(),
            ("b".to_string(), ModelHints::default())
        );
    }

    #[test]
    fn only_chat_model_is_used_when_none_is_requested() {
        let (picked, hints) = choose_model(None, Ok(&[model("solo", None, None)]), "u").unwrap();
        assert_eq!(picked, "solo");
        assert!(hints.discovered);

        let err = choose_model(
            None,
            Ok(&[model("a", None, None), model("b", None, None)]),
            "u",
        )
        .unwrap_err();
        assert!(
            err.contains("pass --model") && err.contains("a, b"),
            "{err}"
        );
        assert!(choose_model(None, Err("http 500"), "u")
            .unwrap_err()
            .contains("http 500"));
    }
}
