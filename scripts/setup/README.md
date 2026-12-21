# Setup scripts

## `verify_setup.py`

Checks that an install can run a prediction, and says what is missing if it cannot.

```bash
python scripts/setup/verify_setup.py                       # default base model, OpenSpliceAI
python scripts/setup/verify_setup.py --base-model spliceai
```

| Group | What it checks | A miss is |
|---|---|---|
| Environment | Python 3.11 or later, the package, the libraries a prediction imports, and the framework the chosen base model runs on | a failure |
| Commands | the console entry points (`agentic-spliceai`, `agentic-spliceai-predict`, `agentic-spliceai-prepare`, `nexus`) | a failure |
| Reference data | the genome FASTA, annotation GTF and model weights, at the paths the resource registry resolves for the chosen base model | a failure |
| API keys | `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `TAVILY_API_KEY` | a warning; prediction needs none |

The exit code is 0 when nothing failed and 1 otherwise, so the script can gate a pipeline. Where each item comes from is described in [`docs/SETUP.md`](../../docs/SETUP.md).
