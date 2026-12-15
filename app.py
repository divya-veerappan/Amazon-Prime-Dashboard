from flask import Flask, render_template, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Graph settings
plt.rcParams.update({
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.titlesize": 14
})


app = Flask(__name__)


# Load Dataset
df = pd.read_csv(
    "C:/Users/divya/OneDrive/Desktop/Amazon Prime Dashboard/amazon_prime_titles.csv"
)

def apply_chart_style(ax, title, xlabel, ylabel, grid_axis="y"):

    ax.set_facecolor("#1b2838")
    ax.figure.set_facecolor("#0f171e")

    ax.set_title(
        title,
        color="white",
        fontsize=14,
        fontweight="bold",
        pad=15
    )

    ax.set_xlabel(xlabel, color="white", fontsize=10)
    ax.set_ylabel(ylabel, color="white", fontsize=10)

    ax.tick_params(axis="both", colors="white")

    ax.grid(
        axis=grid_axis,
        color="white",
        alpha=0.12,
        linestyle="--"
    )

    ax.set_axisbelow(True)

    # Graph border
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#00A8E1")
        spine.set_linewidth(1.2)

# Dashboard Route
@app.route("/")
def home():

    selected_type = request.args.get("type", "All")
    selected_genre = request.args.get("genre", "All").strip() or "All"
    selected_year = request.args.get("year", "All")
    selected_country = request.args.get("country", "All")
    selected_regression = request.args.get("regression", "All")

    search_query = request.args.get("search", "").strip()
    search_results = []

    countries = sorted(set(
        country.strip()
        for country_list in df["country"].dropna()
        for country in country_list.split(",")
    ))

    years = sorted(df["release_year"].dropna().unique(), reverse=True)

    filtered_df = df.copy()

    if selected_type != "All":
        filtered_df = filtered_df[
            filtered_df["type"] == selected_type
        ]

    if selected_genre != "All":
        filtered_df = filtered_df[
            filtered_df["listed_in"].str.contains(
                selected_genre,
                case=False,
                na=False
            )
        ]

    if selected_year != "All":
        filtered_df = filtered_df[
            filtered_df["release_year"].astype(str) == selected_year
        ]

    if selected_country != "All":
        filtered_df = filtered_df[
            filtered_df["country"].str.contains(
                selected_country,
                case=False,
                na=False
            )
        ]

    # Quick Content Search
    if search_query:
        search_results = filtered_df[
            filtered_df["title"].str.contains(
                search_query, case=False, na=False
            )
            | filtered_df["director"].str.contains(
                search_query, case=False, na=False
            )
            | filtered_df["cast"].str.contains(
                search_query, case=False, na=False
            )
        ].head(10).to_dict("records")

    # Surprise Me Feature
    surprise_item = None

    if request.args.get("surprise") == "1" and not filtered_df.empty:
        surprise_item = filtered_df.sample(1).iloc[0].to_dict()

    # Regression Dataset Preparation
    regression_df = filtered_df[
        filtered_df["type"] == "Movie"
    ].copy()

    regression_df["duration_minutes"] = (
        regression_df["duration"]
        .str.extract(r"(\d+)")[0]
    )

    regression_df["duration_minutes"] = pd.to_numeric(
        regression_df["duration_minutes"],
        errors="coerce"
    )

    regression_df = regression_df.dropna(
        subset=["duration_minutes", "release_year"]
    )

    # Regression Algorithm Selection
    regression_models = {
        "Linear Regression": LinearRegression(),

        "Decision Tree Regression": DecisionTreeRegressor(
            random_state=42
        ),

        "Random Forest Regression": RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),

        "SVR": SVR(),

        "Ridge Regression": Ridge(),

        "Lasso Regression": Lasso(max_iter=10000)
    }

    regression_prediction = None
    regression_mae = None
    regression_r2 = None

    if (
        selected_regression in regression_models
        and len(regression_df) >= 10
    ):

        X = regression_df[
            ["release_year", "rating", "listed_in", "country"]
        ]

        y = regression_df["duration_minutes"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        preprocessor = ColumnTransformer([
            (
                "numeric",
                SimpleImputer(strategy="median"),
                ["release_year"]
            ),

            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore"))
                ]),
                ["rating", "listed_in", "country"]
            )
        ])

        regression_pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", regression_models[selected_regression])
        ])

        regression_pipeline.fit(X_train, y_train)

        predictions = regression_pipeline.predict(X_test)

        regression_prediction = round(
            float(predictions.mean()), 1
        )

        regression_mae = round(
            mean_absolute_error(y_test, predictions), 2
        )

        regression_r2 = round(
            r2_score(y_test, predictions), 3
        )

    # KPI Calculations
    total_titles = len(filtered_df)

    total_movies = len(
        filtered_df[filtered_df["type"] == "Movie"]
    )

    total_shows = len(
        filtered_df[filtered_df["type"] == "TV Show"]
    )

    movie_duration = (
        filtered_df[filtered_df["type"] == "Movie"]["duration"]
        .str.extract(r"(\d+)")[0]
        .astype(float)
        .mean()
    )

    tv_seasons = (
        filtered_df[filtered_df["type"] == "TV Show"]["duration"]
        .str.extract(r"(\d+)")[0]
        .astype(float)
        .mean()
    )

    total_directors = filtered_df["director"].dropna().nunique()

    avg_description_length = (
        filtered_df["description"]
        .dropna()
        .str.split()
        .str.len()
        .mean()
    )

    # ==================================
    # 1. MOVIE DURATION DISTRIBUTION
    # ==================================

    movie_duration_data = (
        filtered_df[filtered_df["type"] == "Movie"]["duration"]
        .str.extract(r"(\d+)")[0]
        .astype(float)
        .dropna()
    )

    plt.figure(figsize=(7.5, 5))
    ax = plt.gca()

    counts, bins, patches = ax.hist(
        movie_duration_data,
        bins=20,
        color="#00A8E1",
        edgecolor="#1b2838"
    )

    for count, patch in zip(counts, patches):
        if count > 0:
            ax.text(
                patch.get_x() + patch.get_width() / 2,
                count,
                int(count),
                ha="center",
                va="bottom",
                color="white",
                fontsize=9,
                fontweight="bold"
            )

    apply_chart_style(
        ax,
        "Movie Duration Distribution",
        "Duration (Minutes)",
        "Number of Movies"
    )

    plt.tight_layout()
    plt.savefig("static/movie_duration.png")
    plt.close()

    # ==================================
    # 2. TV SHOW SEASON DISTRIBUTION
    # ==================================

    tv_season_data = (
        filtered_df[filtered_df["type"] == "TV Show"]["duration"]
        .str.extract(r"(\d+)")[0]
        .astype(float)
        .dropna()
    )

    plt.figure(figsize=(7.5, 5))
    ax = plt.gca()

    counts, bins, patches = ax.hist(
        tv_season_data,
        bins=10,
        color="#00D4FF",
        edgecolor="#1b2838"
    )

    for count, patch in zip(counts, patches):
        if count > 0:
            ax.text(
                patch.get_x() + patch.get_width() / 2,
                count,
                int(count),
                ha="center",
                va="bottom",
                color="white",
                fontsize=9,
                fontweight="bold"
            )

    apply_chart_style(
        ax,
        "TV Show Season Distribution",
        "Number of Seasons",
        "Number of TV Shows"
    )

    plt.tight_layout()
    plt.savefig("static/tv_seasons.png")
    plt.close()

    # ==================================
    # 3. MOVIES VS TV SHOWS
    # ==================================

    type_counts = filtered_df["type"].value_counts()

    plt.figure(figsize=(7.5, 5))
    ax = plt.gca()

    bars = ax.bar(
        type_counts.index,
        type_counts.values,
        color="#00A8E1",
        width=0.55
    )

    ax.bar_label(
        bars,
        padding=4,
        color="white",
        fontsize=10,
        fontweight="bold"
    )

    apply_chart_style(
        ax,
        "Movies vs TV Shows",
        "Content Type",
        "Number of Titles"
    )

    plt.tight_layout()
    plt.savefig("static/type_comparison.png")
    plt.close()

    # ==================================
    # 4. RATING VS CONTENT TYPE
    # ==================================

    rating_counts = filtered_df.groupby(
        ["rating", "type"]
    ).size().unstack(fill_value=0)

    plt.figure(figsize=(10, 6.25))
    ax = plt.gca()

    if rating_counts.empty:

        ax.text(
            0.5, 0.5,
            "No data available for selected filters",
            ha="center",
            va="center",
            color="white",
            fontsize=12,
            transform=ax.transAxes
        )

    else:

        colors = [
            "#00A8E1" if col == "Movie" else "#00D4FF"
            for col in rating_counts.columns
        ]

        rating_counts.plot(
            kind="bar",
            ax=ax,
            color=colors,
            width=0.75
        )

        for container in ax.containers:
            ax.bar_label(
                container,
                padding=3,
                color="white",
                fontsize=8,
                fontweight="bold"
            )

        legend = ax.get_legend()

        if legend:
            for item in legend.get_texts():
                item.set_color("white")

    apply_chart_style(
        ax,
        "Rating vs Content Type",
        "Rating",
        "Number of Titles"
    )

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig("static/rating_content.png")
    plt.close()

    # ==================================
    # 5. RELEASE YEAR VS CONTENT COUNT
    # ==================================

    year_counts = (
        filtered_df["release_year"]
        .value_counts()
        .sort_index()
    )

    plt.figure(figsize=(8, 5))
    ax = plt.gca()

    ax.plot(
        year_counts.index,
        year_counts.values,
        color="#00D4FF",
        linewidth=2.5,
        marker="o",
        markersize=4
    )

    apply_chart_style(
        ax,
        "Release Year vs Content Count",
        "Release Year",
        "Number of Titles"
    )

    plt.tight_layout()
    plt.savefig("static/release_year.png")
    plt.close()

    # ==================================
    # 6. TOP 10 COUNTRIES
    # ==================================

    country_counts = (
        filtered_df["country"]
        .dropna()
        .value_counts()
        .head(10)
    )

    plt.figure(figsize=(8, 5))
    ax = plt.gca()

    bars = ax.barh(
        country_counts.index,
        country_counts.values,
        color="#00A8E1",
        height=0.65
    )

    ax.bar_label(
        bars,
        padding=4,
        color="white",
        fontsize=9
    )

    ax.invert_yaxis()

    apply_chart_style(
        ax,
        "Top 10 Countries",
        "Number of Titles",
        "Country",
        grid_axis="x"
    )

    plt.tight_layout()
    plt.savefig("static/top_countries.png")
    plt.close()

    # ==================================
    # 7. TOP 10 GENRES
    # ==================================

    genre_counts = (
        filtered_df["listed_in"]
        .dropna()
        .value_counts()
        .head(10)
    )

    plt.figure(figsize=(8, 5))
    ax = plt.gca()

    bars = ax.barh(
        genre_counts.index,
        genre_counts.values,
        color="#00D4FF",
        height=0.65
    )

    ax.bar_label(
        bars,
        padding=4,
        color="white",
        fontsize=9
    )

    ax.invert_yaxis()

    apply_chart_style(
        ax,
        "Top 10 Genres",
        "Number of Titles",
        "Genre",
        grid_axis="x"
    )

    plt.tight_layout()
    plt.savefig("static/top_genres.png")
    plt.close()

    # ==================================
    # 8. TOP 10 DIRECTORS
    # ==================================

    director_counts = (
        filtered_df["director"]
        .dropna()
        .value_counts()
        .head(10)
    )

    plt.figure(figsize=(8, 5))
    ax = plt.gca()

    bars = ax.barh(
        director_counts.index,
        director_counts.values,
        color="#00A8E1",
        height=0.65
    )

    ax.bar_label(
        bars,
        padding=4,
        color="white",
        fontsize=9
    )

    ax.invert_yaxis()

    apply_chart_style(
        ax,
        "Top 10 Directors",
        "Number of Titles",
        "Director",
        grid_axis="x"
    )

    plt.tight_layout()
    plt.savefig("static/top_directors.png")
    plt.close()

    # Latest 10 Movies
    top_movies = (
        filtered_df[filtered_df["type"] == "Movie"]
        .sort_values(by="release_year", ascending=False)
        [["title", "release_year"]]
        .head(10)
        .to_dict("records")
    )

    # Latest 10 TV Shows
    top_shows = (
        filtered_df[filtered_df["type"] == "TV Show"]
        .sort_values(by="release_year", ascending=False)
        [["title", "release_year"]]
        .head(10)
        .to_dict("records")
    )

    # Send Data to HTML
    return render_template(
        "index.html",
        total_titles=total_titles,
        total_movies=total_movies,
        total_shows=total_shows,
        movie_duration=round(movie_duration, 1),
        tv_seasons=round(tv_seasons, 1),
        total_directors=total_directors,
        avg_description_length=round(avg_description_length, 1),
        selected_type=selected_type,
        selected_genre=selected_genre,
        selected_year=selected_year,
        selected_country=selected_country,
        selected_regression=selected_regression,
        regression_prediction=regression_prediction,
        regression_mae=regression_mae,
        regression_r2=regression_r2,
        years=years,
        countries=countries,
        top_movies=top_movies,
        top_shows=top_shows,
        surprise_item=surprise_item,
        search_query=search_query,
        search_results=search_results
    )


if __name__ == "__main__":
    app.run(debug=True)
