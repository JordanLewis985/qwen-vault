---
name: research
description: Break a question into parts, research each with subagents, and merge the findings into a note.
---
1. Split the question into 2-4 independent sub-questions.
2. Call spawn_agent once per sub-question in the same turn (they run in parallel). In `context`, include
   everything the subagent needs; it cannot see this conversation.
3. Merge the reports. Save the result with write_note (tags: research), linking any notes the subagents wrote.
4. Reply with the answer and the note name.
