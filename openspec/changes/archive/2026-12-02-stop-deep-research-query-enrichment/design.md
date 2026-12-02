# Design

## Context

See proposal.md (Why) for the failure. What shapes the message the agent sends to Deep Research today:

- **Starting turn**: `SupremeAgentChain._run_deep_research_turn` (`statgpt/app/chains/supreme_agent.py`) forces the first call to the start tool. The agent's LLM writes the `query` argument itself, so whatever it adds goes to Deep Research as the user's question. Later calls go through the resume tool's `message` argument, which the LLM also writes.
- **Instructions the agent gets**:
  - `deepResearchSection` in `supreme_agent.yaml`. It is appended to the system prompt on Deep Research turns, and a channel cannot override it. It says "You may rephrase or combine the user's input, but **never invent** answers or details". Nothing says to keep the user's scope, and "rephrase" invites the rewrite seen in the exports.
  - The `DeepResearchArgs.query` description: "The natural language question to research in depth. Make it self-contained…". "Research in depth" reads as a request to make the question deeper.
  - The `ResumeDeepResearchArgs.message` description and the default `resume_tool_description` in `tool_details.py`. A channel can override the default description.
  - The start tool's `description`. It is set per channel, is not in this repository, and may frame the question for the channel's data (in one export the query said "using the provider's research and available economic data").
- **What Deep Research does with the query**: its preparation step checks the query and may rephrase it for clarity (`update_query`), then drafts a plan (`update_plan`). The plan is where Deep Research extends the request: it is broader than the query, and Deep Research's evals check how far it goes. The query StatGPT sends is the input to both steps, so an enriched query becomes a broad query, and the plan extends it once more.
- **Visibility**: the `[DEBUG] Deep Research mediation run N` stage shows the exact `query` or `message` the agent sent. That is how both reported cases were found, and it is how the fix is checked (D3).

## Goals / Non-Goals

**Goals:**
- The query the agent sends at the start, and every resume message, carry the user's request in the user's words. The only changes are resolved references and answers taken from the conversation.
- The prompt states the reason, so a later prompt change does not bring enrichment back.

**Non-Goals:**
- No code check that compares the query with the user's message.
- No change to Deep Research's own query refinement or planning. Fixing plans that are still too broad belongs to the Deep Research repository and its evals.
- No formal eval set for mediation in this change. The fix is checked with ad hoc test cases (D3).
- No change to what Deep Research receives beyond the message text. For example, the chat from before the session is still not replayed to it.
- No change to how the agent answers clarifying questions from context or presents plans.

## Decisions

### D1. Prompt-only: add nothing to the user's request
Replace the "You may rephrase or combine the user's input" bullet of `deepResearchSection` with an **add nothing to the user's request** bullet:
- The rule forbids adding, not changing. A first wording, "do not change the user's query" with resolving references as its one exception, competed with the rule above it ("make every message self-contained"): in local replays the agent sometimes passed a reference on as written. This happened most often with a message that only points to an earlier request, such as "do the same for India", even with an example of that case in the prompt. A rule about additions leaves resolving references to the existing bullet and needs no examples.
- The agent does not add topics, scope, sources, what to report or how to present the answer. A longer list (periods, industries, caveats, kinds of output fields), a "short question stays short" clause and a good/bad example made no difference in replays, so they are left out.
- Reason, stated in the prompt: Deep Research extends the request in its own plan, so anything the agent adds is extended once more and makes the research broader than the user asked.
- Keep "never invent answers or details the user or the conversation has not given".

What differs between the two calls goes into the argument descriptions, which a channel cannot override:
- `DeepResearchArgs.query`: the user's research question, unchanged except for one required change, replacing references to the earlier conversation with concrete details. "In depth" is dropped, because it reads as a request to make the question deeper.
- `ResumeDeepResearchArgs.message`: the user's answer, approval, requested change or question about the plan, in the user's own words and with nothing of the agent's own: no answer to the user's question, no comment, and no copy of the query or plan, which Deep Research keeps itself. Without this, an approval came wrapped in the research query, a requested change came as a rewritten query, and a question about the plan came with the agent's own remark about the plan. This wording is not in the section, because the starting call reads the section too: there, "send every requested change as the user gave it" made a starting message that repeats an earlier request with a change go out as written. The starting call does not get the `message` description.
- The default `resume_tool_description` is not changed. With "pass the user's words on unchanged" added to it, the agent sometimes passed a reference on unresolved, and the section and the `message` description already carry the rule.

Alternative: pass the user's latest message to the start tool verbatim in code, without the LLM writing the `query`. Rejected. It breaks "Messages to Deep Research use the conversation context": "research what drives that indicator" must reach Deep Research with the indicator named, and only the agent can resolve that. It would not cover resume messages either, because the agent has to compose those from context.

Alternative: a code check that rejects or flags a query much longer than the user's message. Rejected. A resolved reference makes a query legitimately longer, and no length or overlap threshold separates the two cases reliably. The mediation debug stage already shows the query for review.

Alternative: change only the tool and argument descriptions. Rejected. A channel can override the start tool's `description` and `resumeToolDescription`, but it cannot override `deepResearchSection`, so the rule must be there for every channel. In replays the descriptions alone were also not enough: without the bullet the agent again added findings of the earlier answer to the question.

### D2. Review channel texts that frame the question
The rule in `deepResearchSection` applies to all channels, but a channel's start tool `description` or system prompt can still tell the agent to frame the question, e.g. "research using the provider's publications". Such text conflicts with D1 and has to be removed from the deployed channel configs. Which sources to use is Deep Research's decision, made from its own configuration. This is a config review on the deployed channels, not a code change.

### D3. Verify by comparing the user's query with the query Deep Research received
The criterion is the message, not the plan or the report: for each case, compare the user's message with the `query` (or resume `message`) in the `[DEBUG] Deep Research mediation run N` stage. A case passes when the two match, apart from resolved references and answers taken from context. Plans and reports vary between runs and depend on Deep Research's own tuning, so they cannot show whether StatGPT added something.

The cases are built ad hoc from the reported chat exports: the two reported questions, a few more short questions of other kinds (a single value, a comparison, a question with a period), and the reference-resolution cases (a research question that refers to an earlier turn, and "add the publication I asked about to the list"). Each case runs several times on a dev deployment, because the enrichment differed between runs. The cases and results go in the PR description. For the latest-value question, the plan is also checked end to end: it must target the latest actual value. This confirms that StatGPT's addition caused the forecast to be picked.

Alternative: add the cases to a formal eval set. Rejected for this change: the fix is urgent, and ad hoc cases are enough for a prompt change whose effect is visible in one stage. A formal mediation eval is a possible follow-up.

## Risks / Trade-offs

- [The fix is prompt-only, so the model can still enrich the query] → Mitigation: the mediation debug stage shows the exact query, the ad hoc cases (D3) run several times each, and the prompt states the reason, which tends to hold better than a bare rule. A code check or a formal eval stays a possible follow-up.
- [Plans may get narrower, and a user who wanted a broad analysis may get less detail] → This is intended. Deep Research's planning decides how far to extend the request, and its evals make it the one place to tune that.
- [The agent may pass on a reference it should have resolved] → Mitigation: the rule forbids only additions, so resolving references stays required by the "self-contained" bullet, and the reference-resolution cases are part of D3.
- [A scope that the user set earlier for all their questions, e.g. "I only care about these two countries", is not a reference, so it no longer reaches Deep Research with the question. When Deep Research then asks for it, the agent asks the user again instead of answering from the conversation] → Not fixed here. Answering Deep Research's questions from the conversation already failed in replays before this change; before, the enriched query hid it. Follow-up.
- [With two publications discussed, "add the publication I asked about" is not asked back: the agent picks the later one] → Not fixed here and not caused by this change: the "Ambiguous reference" scenario failed in replays before it as well. Follow-up.

## Migration Plan

No data migration. Existing sessions are unaffected: the change applies to the next message the agent composes. Rollback means reverting the commit.
