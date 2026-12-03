# Services

| Service | Start | Port | What it does |
|---|---|---|---|
| Bio Lab UI (`bio/`) | `python -m server.bio.app` | 8005 | gene browser, genome view, novel sites, metrics ([user guide](../docs/bio_lab/README.md)) |
| Splice service (`src/agentic_spliceai/server/`) | `agentic-spliceai-server` | 8004 | LLM-generated analysis of splice-site tables; needs `OPENAI_API_KEY` |
| Nexus research server (`src/nexus/`) | `nexus-server` | 8006 | literature research and reports; needs an LLM key |


**Network access.** Services listen on `127.0.0.1` by default. To reach one from another device, set its host:

| Service | Variable |
|---|---|
| Bio Lab UI | `BIO_LAB_HOST=0.0.0.0` |
| Splice service | `SPLICE_AGENT_HOST=0.0.0.0` |
| Nexus research server | `NEXUS_HOST=0.0.0.0` |

Ports: `SPLICE_AGENT_PORT` and `NEXUS_PORT` change the defaults.

None of them has a login. Open them to a network only if you trust everyone on it.
