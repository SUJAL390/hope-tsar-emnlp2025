# HOPE at TSAR 2025: Balancing Control and Complexity

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/release/python-380/)

This repository contains the official source code for the paper **"HOPE at TSAR 2025 Shared Task: Balancing Control and Complexity in Readability-Controlled Text Simplification"** by Sujal Maharjan and Astha Shrestha.

### Abstract

This paper describes our submissions to the TSAR 2025 Shared Task on Readability-Controlled Text Simplification. We present a comparative study of three architectures: a rule-based `Baseline`, a heuristic-driven `Expert` system, and a zero-shot generative T5 `Pipeline` with a semantic guardrail. Our analysis of the official results shows a clear trade-off between the controllability of rule-based systems and the fluency of generative models. We detect that in this zero-shot instance, our simpler, confined systems achieved superior meaning preservation scores compared to the powerful but less predictable generative model.

## 1. Setup and Installation

1.  **Clone the Repository**
    ```bash
    git clone https://github.com/SUJAL390/hope-tsar-emnlp2025.git
    cd hope-tsar-emnlp2025
    ```

2.  **Create a Virtual Environment** (Recommended)
    ```bash
    python3 -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

## 2. System Requirements

-   **CPU-Only Execution:** The `baseline` and `expert` systems run instantly on any modern CPU. The `generative` system and the evaluation notebook will be very slow on a CPU (estimated 1-2 hours).
-   **GPU-Recommended Execution:** For the `generative` system and the evaluation notebook, a GPU with **at least 6GB of VRAM** is strongly recommended for reasonable performance (estimated 10-15 minutes).

## 3. How to Generate System Outputs

Use the `src/run_simplification.py` script to generate outputs. Place the `tsar2025_test_blind.jsonl` file inside the `data/` directory before running.

```bash
# 1. Run the Baseline system
python src/run_simplification.py \
    --system baseline \
    --input_file data/tsar2025_test_blind.jsonl \
    --output_file outputs/baseline_submission.jsonl

# 2. Run the Expert system
python src/run_simplification.py \
    --system expert \
    --input_file data/tsar2025_test_blind.jsonl \
    --output_file outputs/expert_submission.jsonl

# 3. Run the Generative Pipeline system (Requires a GPU for reasonable speed)
python src/run_simplification.py \
    --system generative \
    --input_file data/tsar2025_test_blind.jsonl \
    --output_file outputs/generative_submission.jsonl