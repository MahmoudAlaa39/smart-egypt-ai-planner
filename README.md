# Smart Egypt AI Planner

The Smart Egypt AI Planner is a robust, intelligent backend service designed for the **Smart Egypt Explorer** platform. Built with FastAPI and powered by Machine Learning, this engine generates personalized, budget-aware, and logistically optimized travel itineraries for tourists visiting Egypt.

---

## Key Features

* **Hybrid AI Recommendation Engine:** Utilizes Collaborative Filtering (TruncatedSVD) and Content-Based Filtering (TF-IDF) to recommend attractions based on user interests, nationality, and past ratings.
* **Intelligent Logistics & Routing:** Calculates real-world distances using the Haversine formula, estimating travel times and dynamic transportation costs (Uber, Metro, Bus, Walking).
* **Dynamic Budgeting:** Automatically allocates budgets across categories (Accommodation, Food, Entertainment, etc.) and tracks real-time spending limits.
* **Live Currency Integration:** Fetches real-time USD to EGP exchange rates to ensure precise financial calculations.
* **Culinary & Cultural Engine:** Recommends authentic Egyptian cuisine, complete with recipes and tier-based restaurant matching.
* **Evaluation Pipeline:** Built-in benchmarking suite that automatically calculates system performance metrics (MAE, F1-Score, NDCG, Hit Ratio) and generates visualization charts.

---

## Technology Stack

* **Framework:** FastAPI, Uvicorn
* **Data Science & ML:** Python, Pandas, NumPy, Scikit-Learn (SVD, TF-IDF)
* **Visualization:** Matplotlib, Seaborn
* **Deployment:** Ngrok (for local tunneling to C# clients), Asyncio

---

## Repository Structure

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
```
# Local Installation & Setup

## Option A: Quick Start (Mac/Linux/Git Bash)
If you are in a Bash environment, you can run the provided shell scripts in this order to instantly spin up the environment:

1. Run Create and activate a virtual environment.sh

2. Run Install dependencies.sh

3. Run the application.sh

## Option B: Manual Setup
1. Clone the repository
```
git clone [https://github.com/MahmoudAlaa39/smart-egypt-ai-planner.git](https://github.com/MahmoudAlaa39/smart-egypt-ai-planner.git)
cd smart-egypt-ai-planner
```
2. Create and activate a virtual environment
```
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate
```
3. Install dependencies
```
pip install -r requirements.txt
```
4. Run the application
```
python main.py
```
# API Reference
POST /generate-plan

Generates a complete multi-day itinerary based on user parameters.

Example Request Payload:
```
{
  "arrivalDateTime": "2026-10-01T10:00:00",
  "departureDateTime": "2026-10-05T22:00:00",
  "cityArrival": "Cairo",
  "cityDeparture": "Cairo",
  "nationality": "Foreigner",
  "adults": 2,
  "students": 0,
  "children_6_12": 0,
  "children_under_4": 0,
  "special_needs_count": 0,
  "budgetAmount": 1500.0,
  "budgetType": "Total Trip",
  "tier": "Standard",
  "pacing": "Moderate",
  "cities_to_visit": ["Cairo", "Giza"],
  "inter_city_transport": "Uber",
  "food_type": ["Local", "Grill"],
  "show_recipe_details": true,
  "restrictions": [],
  "include_food": true,
  "guide_needed": false,
  "visited_before": false,
  "accessibility_needs": false,
  "interests": ["History", "Museums"]
}
```
## Response:
Returns a deeply nested JSON object formatted specifically for C# deserialization, including daily schedules, hotel assignments, meal plans, attraction logistics, and full budget breakdowns.
