# UniGuide (prototype)

## Run
1. Install Python 3.8 or newer. No other packages are needed.
2. Optional, for generated answers and Kannada/Hindi, set your Anthropic API key first.
   - macOS/Linux: `export ANTHROPIC_API_KEY=sk-ant-...`
   - Windows (cmd): `set ANTHROPIC_API_KEY=sk-ant-...`
3. Start the server:
   - macOS/Linux: `./run.sh`
   - Windows: double-click `run.bat`
4. Open http://localhost:8000

## Modes
- Without a key: English questions are answered with the closest matching passage and its citation. Kannada and Hindi questions get the refusal message.
- With a key: answers are written from the retrieved passages only, in the language of the question, and the not-found fallback applies.

## Notes
- Sample documents (fees, dates, packages) are invented placeholders. Edit the SEED list in index.html to use real ones.
- Sign-in is a demo and checks no password. Uploads live in browser memory and are lost on reload. PDF extraction, a real vector index and real authentication need a production backend.
