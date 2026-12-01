# Tasks

## 1. Mediation does not change the user's query (prompt only)

- [x] 1.1 In `deepResearchSection` (`statgpt/app/default_prompts/assets/supreme_agent.yaml`), replace the "You may rephrase or combine the user's input" bullet with the "do not change the user's query" bullet from design D1, phrased as a prohibition. The only exception is substituting details from the conversation context for references; in resume messages, answers taken from the conversation are also allowed. Add nothing else: no topics, scope, periods, sources, industries, what to report, presentation or caveats, and no short-to-long rewrite. State the reason (Deep Research extends the request in its own plan). Include the "drivers of inflation in Europe since 2020" good/bad example and keep the "never invent" rule. Add a test in `tests/unit/app/chains/test_supreme_agent_prompt.py` asserting that the section holds the new bullet and its reason and no longer contains "You may rephrase or combine". Verify with `pytest tests/unit/app/chains/test_supreme_agent_prompt.py`.
- [x] 1.2 Update the `DeepResearchArgs.query` description in `statgpt/app/chains/deep_research/deep_research_tool.py` to ask for the user's research question unchanged, without "in depth" and without added scope or instructions, and keep the self-contained rule. Apply the same rule, in short form, to the `ResumeDeepResearchArgs.message` description and the default `resume_tool_description` in `statgpt/common/schemas/tool_details.py`. Verify that `pytest tests/unit/app/chains/test_deep_research_routing.py tests/unit/app/chains/test_deep_research_stage_names.py` still passes.
- [ ] 1.3 Run `make format` and `make lint` and verify that both pass. Then run `make test_unit` and verify that it passes.

## 2. Integration checks

- [ ] 2.1 Review the Deep Research start tool `description` and the system prompt of each deployed channel that has Deep Research enabled (design D2). Remove text that tells the agent to frame or extend the research question, e.g. which sources to use. Verify by listing, in the PR description, the channels checked and the changes made, without naming clients.
- [ ] 2.2 Build the ad hoc test cases from design D3 out of the reported chat exports: "please perform analysis of China economic development in 2024", "Give me the latest data for inflation in Brazil", a few more short questions of other kinds (a single value, a comparison, a question with a period), a research question that refers to an earlier turn, and "add the publication I asked about to the list" with a plan pending. Verify by having the case list reviewed before running it.
- [ ] 2.3 On a dev deployment with debug stages on, run each case from 2.2 at least three times, each starting from a new chat. Pass criterion: the user's message and the `query` or resume `message` in the `[DEBUG] Deep Research mediation run N` stage match, apart from resolved references and answers taken from context; the reference cases name the referenced indicator or publication. Verify by recording every case and its pass/fail result in the PR description.
- [ ] 2.4 For "Give me the latest data for inflation in Brazil", approve the plan and let the research run. Verify that the plan and the report target the latest actual value, not the furthest forecast, which confirms that StatGPT's addition caused the forecast to be picked.

## Workflow follow-up

- Mention in the PR description that channels which override `resumeToolDescription` keep the old wording until they update.
- Sync the delta into `openspec/specs/deep-research/spec.md` and archive the change after review.
