
# **🧠 Chebyshev Neural Networks — Benchmarking & Architecture Comparison**

  

This repository accompanies the forthcoming paper on **Chebyshev polynomial–based neural architectures**, benchmarking their **training and inference efficiency** and exploring **complex hybrid designs** like attention-augmented and hypernetwork-based fully connected models.

----------

## **📂 Repository Structure**

```
.
├── 01Compare_Training_Inference_Times.py   # Timing experiments for training & inference
├── 02ComplexArchitecture.py                # Complex architectures on PMLB datasets
├── results/
│   ├── timing/                             # Stores timing CSVs and plots
│   └── complexArchs/                       # Stores F1-score comparison results
├── requirements.txt
└── README.md
```

Code will be shared shortly once paper is online

----------

## **⚙️ Installation**

  

### **1️⃣ Clone the repository**

```
git clone https://github.com/ashhadulislam/chebyshev-neural-networks.git
cd chebyshev-neural-networks
```

### **2️⃣ Create and activate a Python environment**

```
python -m venv venv
source venv/bin/activate      # Linux / macOS
venv\Scripts\activate         # Windows
```

### **3️⃣ Install dependencies**

```
pip install -r requirements.txt
```

#### **requirements.txt**

```
numpy
pandas
matplotlib
scikit-learn
torch
pmlb
```

----------

## **🧩 Datasets**

  

### **01Compare_Training_Inference_Times.py**

  

Synthetic random data are generated for benchmarking purposes (varying feature dimensions).

No external dataset download is needed.

  

### **02ComplexArchitecture.py**

  

Uses the **PMLB (Penn Machine Learning Benchmark)** suite:

  

> Olson, R. S., et al. _PMLB: a large benchmark suite for machine learning evaluation and comparison._ BioData Mining (2017).

  

Selected classification datasets include:

-   analcatdata_fraud
    
-   hayes_roth
    
-   auto
    
-   movement_libras
    
-   car
    
-   tic_tac_toe
    
-   soybean
    
-   ring
    
-   vowel
    

  

These are automatically fetched using:

```
from pmlb import fetch_data
```

and cached under data/PMLB/.

----------

## **🚀 Usage**

  

### **1️⃣ Compare Training and Inference Times**

```
python 01Compare_Training_Inference_Times.py
```

#### **What it does**

-   Builds and times several neural architectures:
    
    -   SimpleFCNN (baseline MLP)
        
    -   AttentionFCNN (multi-head attention)
        
    -   HyperFCNN (per-input hypernetwork)
        
    -   ChebyFCNN (Chebyshev-polynomial feedforward model)
        
    
-   Measures average **training** and **inference** time per batch across feature sizes.
    
-   Saves:
    
    -   results/timing/training_times.csv
        
    -   results/timing/inference_times.csv
        
    -   Bar-chart PDFs comparing models.
        
    

  

#### **Output example**

```
results/
└── timing/
    ├── training_times.csv
    ├── inference_times.csv
    ├── training_time_bar.pdf
    └── inference_time_bar.pdf
```

----------

### **2️⃣ Evaluate Complex Architectures on Real Datasets**

```
python 02ComplexArchitecture.py
```

#### **What it does**

1.  Fetches datasets from PMLB.
    
2.  Normalizes them with MinMaxScaler.
    
3.  Generates train/validation/test splits.
    
4.  Trains two advanced architectures:
    
    -   AttentionFCNN — adds multi-head self-attention layers.
        
    -   HyperFCNN — generates per-input classifier weights through a hypernetwork.
        
    
5.  Performs multiple experiments per dataset.
    
6.  Logs results (parameter counts and macro-F1 scores) to:
    
    -   results/complexArchs/res2.csv
        
    

  

#### **Output example**

| dataset            | AttentionFCNN_numParams | AttentionFCNN_best_test_f1 | HyperFCNN_numParams | HyperFCNN_best_test_f1 |
|--------------------|------------------------:|----------------------------:|--------------------:|------------------------:|
| analcatdata_fraud  | 8570                   | 0.75                       | 8482               | 0.58                   |

----------

## **📘 File-by-File Description**

  

### **01Compare_Training_Inference_Times.py**

**Section**

**Description**

chebyshev_polynomials_batch, chebyshev_transform_batch

Vectorized generation of Chebyshev polynomials for each feature.

SimpleFCNN, AttentionFCNN, HyperFCNN, ChebyFCNN

Four neural architectures compared for computational cost.

measure_training_time_per_batch, measure_inference_time_per_batch

CUDA-aware high-precision timing functions.

Main loop

Builds models across feature sizes and Chebyshev orders; records and plots timing metrics.

### **02ComplexArchitecture.py**

**Section**

**Description**

chebyshev_polynomial / chebyshev_transform

Recursive scalar-based Chebyshev expansion (for completeness).

get_tensors

Loads dataset, encodes labels, scales data, and returns PyTorch tensors.

AttentionFCNN

Fully connected model with embedded multi-head attention.

HyperFCNN

Hypernetwork that predicts weights and biases dynamically for each input.

train_and_evaluate / evaluate

Generic PyTorch training loops computing accuracy and macro-F1.

Experiment loop

Iterates through selected PMLB datasets and hidden dimension grids; writes results to CSV.

----------

## **📊 Results Summary**

-   **01Compare_Training_Inference_Times** → runtime scalability across architectures.
    
-   **02ComplexArchitecture** → accuracy vs. model complexity on diverse classification tasks.
    

----------

## **🧠 Citation**

  

If you use this code in your research or publication, please cite:

```
Islam, Ashhadul, Abdesselam Bouzerdoum, and Samir Brahim Belhaouari. "Bio-inspired adaptive neurons for dynamic weighting in artificial neural networks." AI Open (2026).
```

```
@article{islam2026bio,
  title={Bio-inspired adaptive neurons for dynamic weighting in artificial neural networks},
  author={Islam, Ashhadul and Bouzerdoum, Abdesselam and Belhaouari, Samir Brahim},
  journal={AI Open},
  year={2026},
  publisher={Elsevier}
}
```

----------
