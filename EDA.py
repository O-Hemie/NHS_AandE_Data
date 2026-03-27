# eda.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import calendar

# Data Loading
def load_data(path="NHS_Data.csv"):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df

# Basic Info
def basic_info(df):
    print("Shape:", df.shape)
    print("\nInfo:")
    print(df.info())
    print("\nDescription:")
    print(df.describe())
    print("\nNull values:\n", df.isnull().sum())
    print("\nHead:\n", df.head())
    print("\nTail:\n", df.tail())

# Compute Metrics
def compute_totals(df):
    df["total_attendance"] = df["ae_type1"] + df["ae_type2"] + df["ae_type3"]
    df["total_admission"] = df["adm_type1"] + df["adm_type2"] + df["adm_type3and4"] + df["adm_other"]
    df["within_4hrs"] = df["ls4_type1"] + df["ls4_type2"] + df["ls4_type3"]
    df["over_4hrs"] = df["gr4_type1"] + df["gr4_type2"] + df["gr4_type3"]
    df["performance_4hrs"] = df["within_4hrs"] / df["total_attendance"] * 100
    df["breach_rate"] = 100 - df["performance_4hrs"]
    df["breach_4to12"] = (df["wait_4to12"] / df["total_attendance"].replace(0, np.nan)) * 100
    df["breach_over12"] = (df["wait_over12"] / df["total_attendance"].replace(0, np.nan)) * 100
    df["nhs_trust"] = df["provider_name"].str.contains("trust", case=False, na=False)
    return df

# Plotting Functions
def plot_trend(df, value_col, title, color="blue", ylabel=None):
    trend = df.groupby("date")[value_col].sum().reset_index()
    plt.figure(figsize=(10,5))
    plt.plot(trend["date"], trend[value_col], color=color)
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel(ylabel if ylabel else value_col)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
    return trend

def plot_yearly_bar(df, metrics, title, colors=None):
    yearly_df = df.groupby(df["date"].dt.year).agg(metrics).reset_index()
    yearly_df.rename(columns={"date": "year"}, inplace=True)

    legend_map = {
        "total_attendance": "Attendance",
        "total_admission": "Admission"
    }
    fig, ax = plt.subplots(figsize=(12,6))
    x = range(len(yearly_df))
    width = 0.25
    for i, col in enumerate(metrics.keys()):
        ax.bar([xi + width*i - width for xi in x], yearly_df[col], width, label=legend_map.get(col, col),
               color=(colors[i] if colors else None))
    ax.set_xticks(x)
    ax.set_xticklabels(yearly_df["year"], rotation=45)
    ax.set_xlabel("Year")
    ax.set_ylabel("Values")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.show()
    return yearly_df


def plot_yearly_attendance_vs_service(df, scale_million=True):
    """
    Plot yearly total attendance vs within 4hrs and over 4hrs service standards.
    
    Parameters:
    - df: DataFrame with columns 'date', 'total_attendance', 'within_4hrs', 'over_4hrs'
    - scale_million: bool, if True scales numbers to millions for readability
    """
    yearly_df = df.groupby(df["date"].dt.year).agg({
        "total_attendance": "sum",
        "within_4hrs": "sum",
        "over_4hrs": "sum"
    }).reset_index()
    yearly_df.rename(columns={"date": "year"}, inplace=True)
    
    # Optionally scale to millions
    if scale_million:
        for col in ["total_attendance", "within_4hrs", "over_4hrs"]:
            yearly_df[col] = yearly_df[col] / 1e6
    
    fig, ax = plt.subplots(figsize=(12, 6))
    x = range(len(yearly_df))
    width = 0.25
    
    ax.bar([i - width for i in x], yearly_df["total_attendance"], width, label="Total Attendance", color="blue")
    ax.bar([i for i in x], yearly_df["within_4hrs"], width, label="Within 4 Hours", color="green")
    ax.bar([i + width for i in x], yearly_df["over_4hrs"], width, label="Over 4 Hours", color="red")
    
    ax.set_xlabel("Year")
    ylabel = "Number of Patients (Millions)" if scale_million else "Number of Patients"
    ax.set_ylabel(ylabel)
    ax.set_title("Total Attendance vs Service Standard (Yearly)")
    ax.set_xticks(x)
    ax.set_xticklabels(yearly_df["year"], rotation=45)
    ax.legend()
    plt.tight_layout()
    plt.show()
    
    return yearly_df  

def plot_performance_vs_breach(yearly_perf):
    fig, ax = plt.subplots(figsize=(12,6))
    x = range(len(yearly_perf))
    width = 0.6
    ax.bar(x, yearly_perf["performance_4hrs"], width, label="Performance (Within 4hrs %)", color="green")
    ax.bar(x, yearly_perf["breach_rate"], width, bottom=yearly_perf["performance_4hrs"],
           label="Breach Rate (%)", color="red")
    ax.set_xlabel("Year")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Performance vs Breach Rate (Yearly)")
    ax.set_xticks(x)
    ax.set_xticklabels(yearly_perf["year"], rotation=45)
    ax.set_ylim(0,100)
    ax.legend()
    plt.tight_layout()
    plt.show()

def plot_yearly_attendance_vs_performance(
    attendance_trend, 
    performance_trend, 
    attendance_color="blue", 
    performance_color="green", 
    performance_as_bar=True
):
    """
    Plot yearly total attendance vs 4-hour performance as a combined line and bar chart.
    
    Parameters:
    - attendance_trend: DataFrame with 'date' and 'total_attendance' columns
    - performance_trend: DataFrame with 'date' and 'performance_4hrs' columns
    - attendance_color: color for attendance line
    - performance_color: color for performance (bar or line)
    - performance_as_bar: if True, show performance as bar; else as line
    """
    
    # Copy to avoid modifying original data
    att = attendance_trend.copy()
    perf = performance_trend.copy()
    
    # Extract year
    att["year"] = att["date"].dt.year
    perf["year"] = perf["date"].dt.year

    # Aggregate yearly metrics
    attendance_yearly = att.groupby("year")["total_attendance"].sum().reset_index()
    # Scale to millions
    attendance_yearly["total_attendance"] = attendance_yearly["total_attendance"] / 1e6

    performance_yearly = perf.groupby("year")["performance_4hrs"].mean().reset_index()

    # Plot
    fig, ax1 = plt.subplots(figsize=(14, 6))

    # Line: Total Attendance
    ax1.plot(
        attendance_yearly["year"],
        attendance_yearly["total_attendance"],
        marker="o",
        linewidth=2,
        label="Total Attendance (M)",
        color=attendance_color
    )
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Total Attendance (Millions)")
    ax1.set_ylim(0, None)
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(attendance_yearly["year"])

    # Secondary axis: Performance
    ax2 = ax1.twinx()
    if performance_as_bar:
        ax2.bar(
            performance_yearly["year"],
            performance_yearly["performance_4hrs"],
            alpha=0.6,
            width=0.6,
            label="Performance (Within 4hrs %)",
            color=performance_color
        )
    else:
        ax2.plot(
            performance_yearly["year"],
            performance_yearly["performance_4hrs"],
            marker="o",
            linewidth=2,
            label="Performance (Within 4hrs %)",
            color=performance_color
        )
    ax2.set_ylabel("Performance (%)")
    ax2.set_ylim(0, 100)

    # Titles and legends
    fig.suptitle("Yearly Attendance vs Performance (Within 4hrs)", fontsize=14, fontweight="bold")
    ax1.legend(loc="upper left")
    ax2.legend(loc="upper right")

    plt.tight_layout()
    plt.show()

def plot_breach_pie(df):
    yearly_breach = df.groupby(df["date"].dt.year).agg({
        "breach_4to12":"sum",
        "breach_over12":"sum"
    }).reset_index()
    breach_data = [yearly_breach["breach_4to12"].sum(), yearly_breach["breach_over12"].sum()]
    labels = ["Wait Time 4-12 Hours", "Wait Time Over 12 Hours"]
    colors = ["orange", "red"]
    fig, ax = plt.subplots(figsize=(10,8))
    ax.pie(breach_data, autopct="%1.1f%%", colors=colors, startangle=90)
    ax.set_title("Percentage Breach Rate by Wait Time Category Over Time")
    ax.legend(labels, loc="lower right")
    plt.tight_layout()
    plt.show()

def plot_department_trends(df):
    dept_perf = df.groupby("date")[["pw4_type1", "pw4_type2", "pw4_type3"]].mean().reset_index()
    dept_long = dept_perf.melt(id_vars="date",
                               value_vars=["pw4_type1", "pw4_type2", "pw4_type3"],
                               var_name="Department", value_name="Performance")
    dept_long["Performance"] = dept_long["Performance"] * 100
    dept_long["Department"] = dept_long["Department"].map({
        "pw4_type1":"Major A&E", "pw4_type2":"Single Specialty", "pw4_type3":"Other A&E"
    })
    plt.figure(figsize=(10,6))
    for dept in dept_long["Department"].unique():
        data = dept_long[dept_long["Department"]==dept]
        plt.plot(data["date"], data["Performance"], marker="o", label=dept)
    plt.xlabel("Year")
    plt.ylabel("Performance (%)")
    plt.title("Performance Trends by Department Over Time")
    plt.ylim(0,100)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_region_performance(df):
    region_perf = df.groupby("region")["performance_4hrs"].mean().reset_index().sort_values("performance_4hrs", ascending=False)
    plt.figure(figsize=(12,8))
    sns.barplot(data=region_perf, y="region", x="performance_4hrs", hue="region", palette="Spectral", dodge=False)
    plt.xlabel("Performance within 4 hours (%)")
    plt.ylabel("Region")
    plt.title("Performance Within 4 Hours by Region Over Time")
    plt.xlim(0,100)
    plt.tight_layout()
    plt.show()

def plot_bottom_providers(df):
    provider_avg = df.groupby(["provider_name","nhs_trust"])[["total_attendance","performance_4hrs"]].mean().reset_index()
    trust = provider_avg[provider_avg["nhs_trust"]]
    non_trust = provider_avg[~provider_avg["nhs_trust"]]
    trust_bottom = trust.sort_values(["performance_4hrs","total_attendance"],ascending=True).head(10)
    non_trust_bottom = non_trust.sort_values(["performance_4hrs","total_attendance"],ascending=True).head(10)
    
    fig, axes = plt.subplots(1,2,figsize=(16,8))
    sns.barplot(data=trust_bottom.sort_values(["performance_4hrs","total_attendance"], ascending=[False,False]),
                y="provider_name", x="performance_4hrs", ax=axes[0], color="#005EB8")
    axes[0].set_title("Bottom 10 Trust Providers Over Time")
    axes[0].set_xlim(0,100)
    
    sns.barplot(data=non_trust_bottom.sort_values(["performance_4hrs","total_attendance"], ascending=[False,False]),
                y="provider_name", x="performance_4hrs", ax=axes[1], color="#009EB8")
    axes[1].set_title("Bottom 10 Independent Sector Organisations Over Time")
    axes[1].set_xlim(0,100)
    
    plt.tight_layout()
    plt.show()

def plot_monthly_seasonality(df):
    df["month"] = df["date"].dt.month
    seasonality = df.groupby("month")["performance_4hrs"].mean().reset_index()
    seasonality["month_name"] = seasonality["month"].apply(lambda x: calendar.month_name[x])
    plt.figure(figsize=(10,6))
    plt.plot(seasonality["month_name"], seasonality["performance_4hrs"], marker="o", color="green")
    plt.title("A&E Performance by Month")
    plt.xlabel("Month")
    plt.ylabel("Percentage within 4 hours")
    plt.ylim(0,100)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_hist_performance(df):
    plt.figure(figsize=(10,6))
    plt.hist(df["performance_4hrs"].dropna(), bins=30, color="green")
    plt.title("Distribution of Percentage Performance (Within 4 Hours)")
    plt.xlabel("Performance %")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()

# Main
if __name__ == "__main__":
    # Load data
    df = load_data()

    # Basic info
    basic_info(df)

    # Compute totals
    df = compute_totals(df)

    # Prepare trend data
    attendance_trend = df.groupby("date")["total_attendance"].sum().reset_index()
    performance_trend = df.groupby("date")["performance_4hrs"].mean().reset_index()

    # Trend plots
    attendance_trend = plot_trend(df, "total_attendance", "Total A&E Attendance Over Time")
    plot_trend(df, "total_admission", "Total Emergency Admissions Over Time", color="teal")

    # Yearly summary
    yearly_metrics = {"total_attendance":"sum", "total_admission":"sum"}
    plot_yearly_bar(df, yearly_metrics, "Yearly Attendance vs Admission", colors=["blue","teal"])

    yearly_perf = df.groupby(df["date"].dt.year).agg({
        "performance_4hrs":"mean",
        "breach_rate":"mean"
    }).reset_index()
    yearly_perf.rename(columns={"date":"year"}, inplace=True)
    plot_yearly_attendance_vs_service(df)
    plot_performance_vs_breach(yearly_perf)
    plot_yearly_attendance_vs_performance(attendance_trend, performance_trend)
    plot_breach_pie(df)

    # Department, Region and Providers performance
    plot_department_trends(df)
    plot_region_performance(df)
    plot_bottom_providers(df)

    # Monthly seasonality
    plot_monthly_seasonality(df)

    # Histogram
    plot_hist_performance(df)