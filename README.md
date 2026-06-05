# 🚦 DRL Traffic Prediction Dashboard

An AI-powered Traffic Signal Prediction and Optimization Dashboard inspired by the IEEE Access 2025 research on Deep Reinforcement Learning (DRL) for intelligent traffic management.

This project predicts traffic conditions, recommends the most suitable traffic control algorithm, and optimizes traffic signal timings using machine learning and analytical traffic models.

---

## 📖 Overview

Traditional traffic signals operate on fixed timers regardless of actual traffic conditions, leading to:

- Increased congestion
- Longer waiting times
- Higher fuel consumption
- Reduced traffic efficiency

This project simulates intelligent traffic control by analyzing traffic parameters and predicting:

- Mean Travel Time (MTT)
- Best-performing traffic control algorithm
- Optimal green signal duration
- Expected improvement compared to traditional Webster control

The implementation is inspired by research conducted by the DISIT Lab, University of Florence.

---

## ✨ Features

### 🚗 Traffic Prediction
Predict traffic performance based on:

- Vehicle Density
- Vehicle Flow (VPH)
- Average Speed
- Green Signal Ratio
- Time of Day
- Traffic Load
- Tram Count
- Weather Conditions
- Signal Phase

### 🤖 Algorithm Recommendation

Compares multiple traffic management approaches:

- SMART A
- MADRL-FC PPO A
- MADRL-FC DQN A
- SADRL-FC DQN
- SUMO Actuated
- Webster Method

and recommends the best option for the current traffic scenario.

### 🚦 Signal Timing Optimization

Generates:

- Optimal Green Time
- Red Time Distribution
- Phase-Based Signal Recommendations

### 📊 Interactive Dashboard

Includes multiple pages:

- Main Predictor
- Algorithm Comparison
- Signal Timing Optimizer
- Batch Prediction
- Prediction History
- Model Insights

### 🧠 Machine Learning Models

Supports:

- MTT Prediction (Regression)
- Algorithm Recommendation (Classification)
- Signal Timing Optimization (Regression)

with analytical fallback when trained models are unavailable.

---

## 🏗️ Project Structure

```text
.
├── app.py                  # Flask Dashboard Application
├── train_models.py         # Dataset generation and model training
├── requirements.txt
├── data/
├── models/
├── templates/
└── README.md
```

---

## 🔬 Algorithms Included

| Algorithm | Description |
|------------|------------|
| SMART A | Real-time adaptive traffic control |
| MADRL-FC PPO A | Multi-Agent Deep Reinforcement Learning (PPO) |
| MADRL-FC DQN A | Multi-Agent Deep Reinforcement Learning (DQN) |
| SADRL-FC DQN | Single-Agent Deep Reinforcement Learning |
| SUMO Actuated | Traffic-responsive signal control |
| Webster | Traditional fixed-cycle traffic control |

---

## ⚙️ Installation

### 1. Clone Repository

```bash
git clone https://github.com/yourusername/drl-traffic-prediction-dashboard.git
cd drl-traffic-prediction-dashboard
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

Activate:

**Windows**

```bash
venv\Scripts\activate
```

**Linux/Mac**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Running the Application

### Train Models

```bash
python train_models.py
```

### Launch Dashboard

```bash
python app.py
```

Open:

```text
http://localhost:5050
```

---

## 📈 Model Inputs

The dashboard accepts:

| Feature | Description |
|----------|------------|
| Density | Traffic density (0–1) |
| Flow | Vehicles per hour |
| Velocity | Average speed |
| Green Ratio | Green signal allocation |
| Hour | Time of day |
| Load | Traffic load multiplier |
| Trams | Number of approaching trams |
| Weather | Clear, Rain, Heavy Rain, Fog |
| Phase | Current signal phase |

---

## 📊 Outputs

The system predicts:

- Mean Travel Time (MTT)
- Best Traffic Control Algorithm
- Confidence Score
- Optimal Green Time
- Traffic Situation Classification
- Savings Compared to Webster Method

---

## 🛠️ Tech Stack

- Python
- Flask
- Pandas
- NumPy
- Scikit-Learn
- Joblib
- Chart.js
- HTML/CSS/JavaScript

---

## 📚 Research Inspiration

Inspired by:

**IEEE Access (2025)**

Deep Reinforcement Learning for Urban Traffic Signal Optimization

DISIT Lab, University of Florence

The original research evaluates different DRL approaches for adaptive traffic signal control and demonstrates significant reductions in travel time compared to traditional fixed-time methods.

---

## 📄 License

This project is developed for educational and research purposes.

---

## 👨‍💻 Author

Saketh Kumar Reddy Obili

Passionate about Artificial Intelligence, Machine Learning, and Intelligent Transportation Systems.
