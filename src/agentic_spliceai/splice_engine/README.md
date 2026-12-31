# Splice Engine - Base Layer Integration

This module provides splice site prediction capabilities by integrating the base layer from the meta-spliceai project.

## Overview

The splice engine enables agentic-spliceai to perform true splice site prediction using state-of-the-art models like SpliceAI and OpenSpliceAI. It wraps the meta-spliceai base layer with a simplified, user-friendly interface.

## Features

- **Multiple Base Models**: Support for SpliceAI (GRCh37) and OpenSpliceAI (GRCh38)
- **Flexible Interface**: CLI and Python API
- **Memory Efficient**: Handles large-scale genome analysis
- **Production Ready**: Robust checkpointing and error handling

## Quick Start

### CLI

```bash
# Predict for genes
agentic-spliceai-predict --genes BRCA1 TP53

# Predict for chromosome
agentic-spliceai-predict --chromosomes 21
```

### Python API

```python
from agentic_spliceai.splice_engine.api import quick_predict

# Simple prediction
results = quick_predict(genes=["BRCA1", "TP53"])
positions = results["positions"]
```

## Requirements

This module requires **meta-spliceai** to be installed:

```bash
cd /path/to/meta-spliceai
mamba activate agentic-spliceai
pip install -e .
```

## Documentation

See the comprehensive guide: `docs/base_layer/01_running_a_base_model.md`

## Module Structure

```
splice_engine/
├── __init__.py       # Main API (quick_predict, run_base_model_predictions)
├── cli.py            # CLI interface (agentic-spliceai-predict)
├── api.py            # High-level Python API (SplicePredictionAPI)
└── README.md         # This file
```

## Entry Points

1. **CLI**: `agentic-spliceai-predict` - Command-line interface
2. **Simple API**: `quick_predict()` - Quick predictions
3. **Full API**: `run_base_model_predictions()` - Complete control
4. **OOP API**: `SplicePredictionAPI` - Object-oriented interface

## Examples

See `/examples/splice_prediction_example.py` for complete examples.

## Integration with Meta-SpliceAI

This module is a thin wrapper around meta-spliceai's base layer:

- **meta-spliceai**: Provides the core prediction engine
- **agentic-spliceai**: Provides simplified interface and integration

The design follows the base-layer integration guide in the
[meta-spliceai](https://github.com/pleiadian53/meta-spliceai) repository
(`docs/base_models/BASE_LAYER_INTEGRATION_GUIDE.md`).

## License

MIT License - Same as parent project
