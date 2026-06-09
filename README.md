# Smart Egypt AI Planner

The Smart Egypt AI Planner is a robust, intelligent backend service designed for the **Smart Egypt Explorer** platform. Built with FastAPI and powered by Machine Learning, this engine generates personalized, budget-aware, and logistically optimized travel itineraries for tourists visiting Egypt.

---

## 🚀 Key Features

* **Hybrid AI Recommendation Engine:** Utilizes Collaborative Filtering (TruncatedSVD) and Content-Based Filtering (TF-IDF) to recommend attractions based on user interests, nationality, and past ratings.
* **Intelligent Logistics & Routing:** Calculates real-world distances using the Haversine formula, estimating travel times and dynamic transportation costs (Uber, Metro, Bus, Walking).
* **Dynamic Budgeting:** Automatically allocates budgets across categories (Accommodation, Food, Entertainment, etc.) and tracks real-time spending limits.
* **Live Currency Integration:** Fetches real-time USD to EGP exchange rates to ensure precise financial calculations.
* **Culinary & Cultural Engine:** Recommends authentic Egyptian cuisine, complete with recipes and tier-based restaurant matching.
* **Evaluation Pipeline:** Built-in benchmarking suite that automatically calculates system performance metrics (MAE, F1-Score, NDCG, Hit Ratio) and generates visualization charts.

---

## 🛠️ Technology Stack

* **Framework:** FastAPI, Uvicorn
* **Data Science & ML:** Python, Pandas, NumPy, Scikit-Learn (SVD, TF-IDF)
* **Visualization:** Matplotlib, Seaborn
* **Deployment:** Ngrok (for local tunneling to C# clients), Asyncio

---

## 📂 Repository Structure

```text
smart-egypt-ai-planner/
├── main.py                          # Core FastAPI application and ML logic
├── requirements.txt                 # Python dependencies
├── .gitignore                       # Version control exclusion rules
├── README.md                        # Documentation
├── Egypt_Attractions.csv            # Dataset: Attractions & pricing details
├── Egypt_Attractions_Ratings.csv    # Dataset: Historical user interaction data
├── Egypt_Hotels.csv                 # Dataset: Accommodation details
├── Egyptian_Restaurants.csv         # Dataset: Dining options
└── Egypt_Food_Recipe_Data.csv       # Dataset: Cultural dishes and recipes