mod common;

use common::{given, humanify, litellm_url, JudgeConfig};

// Runs against a LiteLLM proxy (see .github/workflows/e2e-litellm.yml) that
// serves one chat alias, so the renamer finds the model itself.
#[tokio::test]
#[ignore]
async fn unminifies_example_file_with_litellm() {
    given("fixtures/example.min.js")
        .judged_by(JudgeConfig::litellm("humanify-e2e"))
        .judge_says_minified()
        .await
        .when(humanify().litellm().base_url(&litellm_url()))
        .await
        .then_judge_says_one_of(&["EXCELLENT", "GOOD"])
        .await;
}
