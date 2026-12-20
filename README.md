# 🌴 PalmLodestar: Crease-Guided Learning for Cross-Dataset Palmprint Verification

 
---

## 📌 Overview

Cross-dataset palmprint verification remains challenging because variations in imaging conditions can substantially alter palm appearance and compromise feature consistency across datasets.

To address this challenge, we propose **PalmLodestar**, a crease-guided framework for robust cross-dataset palmprint verification. The framework integrates structural guidance, appearance-aware representation learning, and reliability-guided matching to improve identity discrimination under cross-dataset variations.

PalmLodestar consists of three complementary components:

- 🧭 **CreaseCompass:** Integrates crease strength and orientation into feature learning to emphasize discriminative palm structures.
- 🎨 **StyleMirage:** Employs Fourier-based amplitude mixing with crease-aware consistency regularization to preserve identity representations under appearance variations.
- 🌊 **TrustTide:** Combines global feature similarity with pairwise regional similarity weighted by the joint crease reliability of corresponding regions.

Unlike conventional adaptation-based approaches, PalmLodestar follows a **source-only training paradigm**, requiring neither target-domain training nor fine-tuning.

We evaluate the proposed framework on three public palmprint datasets—TJU, PolyU, and IITD—across six cross-dataset transfer directions using Rank-1 identification accuracy and Equal Error Rate (EER).

## 🖼️ Framework Architecture

\<p align="center">
<img width="6575" height="2770" alt="mainfig" src="https://github.com/user-attachments/assets/3718e4bf-a278-4116-8d3a-aae8558c245d" />

\</p>

\<p align="center">
&#x20; \<em>Overall architecture of PalmLodestar, illustrating crease-guided feature learning, Fourier-based appearance augmentation, and reliability-guided cross-dataset matching.\</em>
\</p>

## ✨ Key Contributions

1. **Crease-guided representation learning:** Incorporates palm crease strength and orientation to enhance structurally discriminative representations.
2. **Appearance-robust feature learning:** Introduces Fourier-based amplitude mixing and crease-aware consistency regularization to improve robustness against imaging variations.
3. **Reliability-guided verification:** Combines global and regional similarities through crease-based regional reliability.
4. **Source-only generalization:** Evaluates cross-dataset verification without target-domain training or fine-tuning.

## 🧩 Methodology

| Component        | Main Function                         |
| ---------------- | ------------------------------------- |
| 🧭 CreaseCompass | Crease-guided feature learning        |
| 🎨 StyleMirage   | Fourier-based appearance augmentation |
| 🌊 TrustTide     | Crease-reliability-guided matching    |

## 📚 Datasets

We evaluate PalmLodestar using three public palmprint datasets.

| Dataset   | Description                            | Official Resource                                                               |
| --------- | -------------------------------------- | ------------------------------------------------------------------------------- |
| **TJU**   | Tongji Contactless Palmprint Dataset   | [Dataset page](https://cslinzhang.github.io/ContactlessPalm/)                   |
| **PolyU** | PolyU Palmprint Database               | [Biometrics Research Center](https://www4.comp.polyu.edu.hk/~biometrics/)       |
| **IITD**  | IIT Delhi Touchless Palmprint Database | [Dataset page](https://www4.comp.polyu.edu.hk/~csajaykr/IITD/Database_Palm.htm) |

> **Dataset access:** The original dataset images are not redistributed in this repository. Please obtain the datasets from their respective providers and comply with their application, licensing, and research-use requirements.

## 🔬 Cross-Dataset Evaluation

PalmLodestar investigates six cross-dataset transfer directions:

- TJU → PolyU
- TJU → IITD
- PolyU → TJU
- PolyU → IITD
- IITD → TJU
- IITD → PolyU

**Evaluation protocol:**

- Train using the source dataset.
- Evaluate on a different target dataset.
- Do not perform target-domain training or fine-tuning.

**Evaluation metrics:**

- **Rank-1:** Rank-1 identification accuracy.
- **EER:** Equal Error Rate.

## 📂 Repository Structure

```text
PalmLodestar/
│
├── ablution.py
├── cost.py
├── main.py
├── palm_lodestar.py
├── qulatative.py
│
├── assets/
│   └── palm_lodestar_framework.png
│
└── README.md
```

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/khansobuz/PalmLodestar.git
cd PalmLodestar
```

Install the required dependencies according to your experimental environment and implementation.

> Detailed dependency versions and environment configuration will be provided with the finalized implementation.

## 🚀 Usage

The repository contains the main implementation and supporting scripts:

| File               | Description                              |
| ------------------ | ---------------------------------------- |
| `main.py`          | Main execution script                    |
| `palm_lodestar.py` | PalmLodestar framework implementation    |
| `ablution.py`      | Supporting implementation                |
| `cost.py`          | Computational cost analysis              |
| `qulatative.py`    | Qualitative evaluation and visualization |

Refer to the individual scripts for execution arguments and configuration requirements.

## 📊 Experimental Results

PalmLodestar is evaluated across six cross-dataset transfer directions using Rank-1 identification accuracy and EER.

Detailed quantitative comparisons, ablation studies, and qualitative visualizations will be added here.

## 📝 Citation

If you find this work useful, please consider citing our paper:

```bibtex
@article{khan2026palmlodestar,
  title={PalmLodestar: Crease-Guided Learning for Cross-Dataset Palmprint Verification},
  author={Khan, Md Sabuj and Zhong, Ting and Zamir, Muhammad and Zhou, Fan},
  journal={Under preparation},
  year={2026}
}
```

## 🙏 Acknowledgements

We acknowledge the providers of the TJU, PolyU, and IITD palmprint datasets for making their research resources available to the academic community.

## 📬 Contact

**Md Sabuj Khan**

School of Information and Software Engineering
University of Electronic Science and Technology of China (UESTC)
Chengdu, China

---

\<p align="center">   ⭐ If you find this research useful, please consider starring this repository!   \<br>   \<strong>PalmLodestar — Learning robust palmprint representations across domains.\</strong> \</p>
