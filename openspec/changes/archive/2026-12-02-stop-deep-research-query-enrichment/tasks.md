# Tasks

## 1. Mediation adds nothing to the user's request (prompt only)

- [x] 1.1 In `deepResearchSection` (`statgpt/app/default_prompts/assets/supreme_agent.yaml`), replace the "You may rephrase or combine the user's input" bullet with the "add nothing to the user's request" bullet from design D1. It forbids additions (topics, scope, sources, what to report, how to present the answer) and leaves resolving references to the "self-contained" bullet above it. State the reason (Deep Research extends the request in its own plan) and keep the "never invent" rule. Add a test in `tests/unit/app/chains/test_supreme_agent_prompt.py` asserting that the section holds the new bullet and its reason and no longer contains "You may rephrase or combine". Verify with `pytest tests/unit/app/chains/test_supreme_agent_prompt.py`.
- [x] 1.2 Update the `DeepResearchArgs.query` description in `statgpt/app/chains/deep_research/deep_research_tool.py` to ask for the user's research question unchanged apart from resolved references, without "in depth". Update the `ResumeDeepResearchArgs.message` description to ask for the user's own words with nothing of the agent's own (no answer, no comment, no copy of the query or plan), and add a test for it. Leave the default `resume_tool_description` in `statgpt/common/schemas/tool_details.py` as it is (design D1). Verify that `pytest tests/unit/app/chains/test_deep_research_routing.py tests/unit/app/chains/test_deep_research_stage_names.py` still passes.
- [x] 1.3 Run `make format` and `make lint` and verify that both pass. Then run `make test_unit` and verify that it passes.

## 2. Integration checks

- [x] 2.1 Review the Deep Research start tool `description` and the system prompt of each deployed channel that has Deep Research enabled (design D2). Remove text that tells the agent to frame or extend the research question, e.g. which sources to use. Verify by listing, in the PR description, the channels checked and the changes made, without naming clients.
- [x] 2.2 Build the ad hoc test cases from design D3 out of the reported chat exports: "please perform analysis of China economic development in 2024", "Give me the latest data for inflation in Brazil", a few more short questions of other kinds (a single value, a comparison, a question with a period), a research question that refers to an earlier turn, and "add the publication I asked about to the list" with a plan pending. Verify by having the case list reviewed before running it.
- [x] 2.3 On a dev deployment with debug stages on, run each case from 2.2 at least three times, each starting from a new chat. Pass criterion: the user's message and the `query` or resume `message` in the `[DEBUG] Deep Research mediation run N` stage match, apart from resolved references and answers taken from context; the reference cases name the referenced indicator or publication. Verify by recording every case and its pass/fail result in the PR description.
- [x] 2.4 For "Give me the latest data for inflation in Brazil", approve the plan and let the research run. Verify that the plan and the report target the latest actual value, not the furthest forecast, which confirms that StatGPT's addition caused the forecast to be picked.

## Workflow follow-up

- Sync the delta into `openspec/specs/deep-research/spec.md` and archive the change after review.
