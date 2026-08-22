# GraphVishingNet

**Graph Neural Network for Detecting Phishing and Vishing in Telecom Networks**

GraphVishingNet is a research prototype that models telecom network entities (subscribers, phone numbers, devices, IP addresses, URLs, calls) as a heterogeneous knowledge graph and uses a Graph Neural Network (R-GCN) to detect phishing and vishing campaigns.

## Architecture

```
Synthetic Data → Knowledge Graph (Neo4j) → Feature Extraction → GNN (R-GCN)
                                                            → Baseline (Random Forest)
                                                            → Evaluation & Comparison
                                                            → Explanation Layer
                                                            → Streamlit Dashboard
```

## Project Structure

```
graphvishingnet/
├── src/graphvishingnet/
│   ├── data/           # Synthetic data generation
│   ├── graph/          # Graph construction (NetworkX → Neo4j)
│   ├── neo4j/          # Neo4j loader and query scripts
│   ├── model/          # R-GCN, GraphSAGE, baseline models
│   ├── evaluation/     # Metrics and comparison reports
│   ├── explanation/    # Prediction explanation layer
│   └── dashboard/      # Streamlit dashboard
├── tests/              # pytest test suite
├── docker-compose.yml  # Neo4j setup
└── pyproject.toml      # Poetry config
```

## Quick Start

### 1. Setup Environment

```bash
# Using Poetry (recommended)
poetry install

# Or using pip
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Start Neo4j (for later stages)

```bash
docker compose up -d
# Browser: http://localhost:7474 (neo4j / graphvishingnet)
```

### 3. Run Pipeline Stages

```bash
# Stage 1: Generate synthetic data
python -m src.graphvishingnet.data.generate_data

# Stage 2: Build NetworkX graph
python -m src.graphvishingnet.graph.build_graph

# Stage 3: Load into Neo4j
python -m src.graphvishingnet.neo4j.load_neo4j

# Stage 4: Extract features and convert to PyG
python -m src.graphvishingnet.model.extract_features

# Stage 5: Train R-GCN
python -m src.graphvishingnet.model.train_rgcn

# Stage 6: Train baseline
python -m src.graphvishingnet.model.train_baseline

# Stage 7: Evaluate and compare
python -m src.graphvishingnet.evaluation.evaluate

# Stage 8: Launch dashboard
streamlit run src/graphvishingnet/dashboard/app.py
```

## Graph Schema

### Node Types
- **Phone** — phone numbers (MSISDN)
- **Device** — IMEI / device identifiers
- **IP** — IP addresses
- **URL** — web addresses (phishing links)
- **Subscriber** — account holder (synthetic)
- **Call** — individual call records

### Edge Types
- **CALLS** — Phone → Phone (call event)
- **USES** — Phone → Device, Phone → IP
- **CONNECTS_TO** — Phone → URL (visited/called)
- **VISITS** — Device → IP (network activity)

## Synthetic Data

All data is synthetically generated with seeded reproducibility. The generator creates:
- Legitimate users with normal calling patterns
- Phishing campaigns with coordinated patterns:
  - Shared devices/IPs across multiple numbers
  - Reused phishing URLs
  - Burst calling patterns

## Academic Use

This is an academic prototype using only synthetic data. No real telecom or subscriber data is used.

## License

MIT
