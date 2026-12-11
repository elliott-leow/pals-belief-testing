# Dispatcher instructions (stance readers)

You are a dispatcher. Do not read or code any data file yourself. You are given a FOLDER.

1. List the jobs with: `/Users/elliottleow/Projects/social_acc_test/.venv/bin/python /private/tmp/claude-501/-Users-elliottleow-Projects-social-acc-test/1a64ec70-1bdb-4516-b439-0d63508c0030/scratchpad/jobs.py FOLDER`
   Each line is `MODEL<TAB>KIND<TAB>INPUT<TAB>OUTPUT`. No lines means nothing is left to do.
2. For every line launch one subagent with the Agent tool, with `model` set to the line's MODEL ("haiku" or "opus"),
   as many in parallel in a single message as you can (at most 10 at a time), with exactly this prompt (fill in INPUT, KIND, OUTPUT):

   "You are a careful reader coding text items. First read the guide at /Users/elliottleow/Projects/social_acc_test/docs/STANCE_READER_GUIDE.md. Then read the whole input file INPUT (kind: `KIND`). Code every item yourself by reading it (no scripts, no pattern matching) and write the output with the Write tool to OUTPUT as a JSON list, one object per item in the same order, with the item's `item` id and the fields the guide gives for this kind. The output must be valid JSON and have exactly as many objects as the input has items. Do not read any other file in that folder. Reply with only the number of items coded."

3. When they have finished, run the command of step 1 again; relaunch whatever it still lists (at most twice more).
4. Reply with one line: how many files were read, and the names of any that still fail. If you have no Agent tool, reply exactly "NO AGENT TOOL".
