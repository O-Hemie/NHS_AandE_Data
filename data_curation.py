import requests
import pandas as pd
import re
from datetime import datetime


def get_financial_years(start=2018):
    current_year = datetime.now().year
    return [f"{y}-{(y+1)%100:02d}" for y in range(start, current_year + 1)]


def clean_file(url):
    df = pd.read_excel(url, sheet_name="Provider Level Data")

    column_name = df.iloc[4, 1].replace(":", "")
    period_value = df.iloc[4, 2]

    df = df.drop(list(range(0, 14)) + [15]).reset_index(drop=True)

    df.columns = df.iloc[0]
    df = df.iloc[1:].reset_index(drop=True)

    df = df.dropna(axis=1, how="all")
    df = df.dropna(axis=0, how="all")

    df.insert(0, column_name, period_value)

    df.drop(df.columns[[7, 11, 15, 16, 23, 25]], axis=1, inplace=True)
    df = df.iloc[:, :-1]
    df = df.dropna()

    return df


def fetch_all_data():
    financial_years = get_financial_years()
    all_data = []

    for fy in financial_years:
        url = f"https://www.england.nhs.uk/statistics/statistical-work-areas/ae-waiting-times-and-activity/ae-attendances-and-emergency-admissions-{fy}/"
        print("Downloading:", url)

        try:
            page = requests.get(url)
        except:
            print("Could not access page.")
            continue

        links = re.findall(r'href="(.*?AE-by-provider.*?\.xls)"', page.text, re.IGNORECASE)
        links = [link for link in links if "quarter" not in link.lower()]

        for link in links:
            if not link.startswith("http"):
                link = "https://www.england.nhs.uk" + link

            try:
                cleaned_df = clean_file(link)
                all_data.append(cleaned_df)
            except Exception as e:
                print("Skipped:", e)

    return all_data


def clean_combined_data(all_data):
    all_data_clean = []

    for df in all_data:
        cols = pd.Series(df.columns)
        dup_count = cols.groupby(cols).cumcount()
        df.columns = cols + dup_count.replace(0, '').astype(str)
        all_data_clean.append(df)

    final_df = pd.concat(all_data_clean, ignore_index=True)
    return final_df


def transform_data(df):
    rename_column = {
        "Period": "date",
        "Code": "prov_code",
        "Region": "region",
        "Name": "provider_name",

        df.columns[4]: "ae_type1",
        df.columns[5]: "ae_type2",
        df.columns[6]: "ae_type3",

        df.columns[7]: "ls4_type1",
        df.columns[8]: "ls4_type2",
        df.columns[9]: "ls4_type3",

        df.columns[10]: "gr4_type1",
        df.columns[11]: "gr4_type2",
        df.columns[12]: "gr4_type3",

        df.columns[13]: "pw4_type1",
        df.columns[14]: "pw4_type2",
        df.columns[15]: "pw4_type3",

        df.columns[16]: "adm_type1",
        df.columns[17]: "adm_type2",
        df.columns[18]: "adm_type3and4",
        df.columns[19]: "adm_other",
        df.columns[20]: "wait_4to12",
        df.columns[21]: "wait_over12",
    }

    df = df.rename(columns=rename_column)

    df["date"] = pd.to_datetime(df["date"], format="%B %Y", errors="coerce")

    cols_to_convert = df.columns[4:22]
    for col in cols_to_convert:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    return df


def main():
    all_data = fetch_all_data()
    df = clean_combined_data(all_data)
    df = transform_data(df)

    df.to_csv("NHS_Data.csv", index=False)
    print("✅ Data saved as NHS_Data.csv")


if __name__ == "__main__":
    main()