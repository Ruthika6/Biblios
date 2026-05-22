# 📚 Biblios — AI Book Recommender System

An AI-powered Book Recommendation System built using Python, Flask, and Scikit-learn.  
The system recommends books based on title, genre, author, and description using TF-IDF Vectorization and Cosine Similarity.

---

## 🚀 Features

- Smart book recommendations
- Search by title, author, or genre
- Genre-based recommendations
- REST API integration
- Responsive modern UI

---

## 🛠️ Tech Stack

- Python
- Flask
- Scikit-learn
- Pandas
- NumPy
- HTML
- CSS
- JavaScript

---

## 📂 Project Structure

```bash
book_recommender_system/
│
├── app.py
├── recommender.py
├── requirements.txt
├── README.md
│
├── data/
│   └── books.csv
│
├── templates/
│   └── index.html
│
└── static/
    └── style.css
```

---

## ⚙️ Installation

### Clone Repository

```bash
git clone https://github.com/Ruthika6/Biblios.git
cd Biblios
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

#### Windows

```bash
venv\Scripts\activate
```

#### Mac/Linux

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Application

```bash
python app.py
```

---

## 🌐 Open in Browser

```bash
http://127.0.0.1:5000
```

---

## 🔌 API Endpoints

| Endpoint | Description |
|----------|-------------|
| `/api/recommend?title=1984` | Recommend similar books |
| `/api/search?q=Harry` | Search books |
| `/api/genre?name=Fantasy` | Genre recommendations |
| `/api/books` | Browse books |
| `/api/genres` | List all genres |

---

## 🧠 Machine Learning Used

- TF-IDF Vectorization
- Cosine Similarity
- Content-Based Recommendation System

---

## 👩‍💻 Author

Ruthika Reddy

GitHub: https://github.com/Ruthika6
