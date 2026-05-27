"""
Transaction data simulator based on:
"Reproducible Machine Learning for Credit Card Fraud Detection - Practical Handbook"
https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/SimulatedDataset.html

Implements all 5 steps:
1. Customer profiles generation
2. Terminal profiles generation
3. Association of customer profiles to terminals
4. Generation of transactions
5. Fraud scenarios generation (3 scenarios)
"""

import pandas as pd
import numpy as np
import datetime
import random
import os
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def generate_customer_profiles_table(n_customers, random_state=0):
    np.random.seed(random_state)

    customer_id_properties = []
    for customer_id in range(n_customers):
        x_customer_id = np.random.uniform(0, 100)
        y_customer_id = np.random.uniform(0, 100)
        mean_amount = np.random.uniform(5, 100)
        std_amount = mean_amount / 2
        mean_nb_tx_per_day = np.random.uniform(0, 4)

        customer_id_properties.append([
            customer_id,
            x_customer_id, y_customer_id,
            mean_amount, std_amount,
            mean_nb_tx_per_day,
        ])

    customer_profiles_table = pd.DataFrame(
        customer_id_properties,
        columns=[
            "CUSTOMER_ID",
            "x_customer_id", "y_customer_id",
            "mean_amount", "std_amount",
            "mean_nb_tx_per_day",
        ],
    )
    return customer_profiles_table


def generate_terminal_profiles_table(n_terminals, random_state=0):
    np.random.seed(random_state)

    terminal_id_properties = []
    for terminal_id in range(n_terminals):
        x_terminal_id = np.random.uniform(0, 100)
        y_terminal_id = np.random.uniform(0, 100)
        terminal_id_properties.append([terminal_id, x_terminal_id, y_terminal_id])

    terminal_profiles_table = pd.DataFrame(
        terminal_id_properties,
        columns=["TERMINAL_ID", "x_terminal_id", "y_terminal_id"],
    )
    return terminal_profiles_table


def get_list_terminals_within_radius(customer_profile, x_y_terminals, r):
    x_y_customer = customer_profile[["x_customer_id", "y_customer_id"]].values.astype(float)
    squared_diff_x_y = np.square(x_y_customer - x_y_terminals)
    dist_x_y = np.sqrt(squared_diff_x_y[:, 0] + squared_diff_x_y[:, 1])
    available_terminals = list(np.where(dist_x_y < r)[0])
    return available_terminals


def generate_transactions_table(customer_profile, start_date, nb_days):
    customer_transactions = []

    random.seed(int(customer_profile.CUSTOMER_ID))
    np.random.seed(int(customer_profile.CUSTOMER_ID))

    for day in range(nb_days):
        nb_tx = np.random.poisson(customer_profile.mean_nb_tx_per_day)
        if nb_tx > 0:
            for _ in range(nb_tx):
                # Transaction time: normally distributed around noon (43200s), std=20000s
                time_tx = int(np.random.normal(86400 / 2, 20000))
                if 0 < time_tx < 86400:
                    amount = np.random.normal(
                        customer_profile.mean_amount, customer_profile.std_amount
                    )
                    if amount < 0:
                        amount = np.random.uniform(0, customer_profile.mean_amount)
                    amount = np.round(amount, decimals=2)

                    if len(customer_profile.available_terminals) > 0:
                        terminal_id = random.choice(customer_profile.available_terminals)
                        customer_transactions.append([
                            customer_profile.CUSTOMER_ID,
                            terminal_id,
                            day, time_tx, amount,
                        ])

    customer_transactions = pd.DataFrame(
        customer_transactions,
        columns=["CUSTOMER_ID", "TERMINAL_ID", "TX_TIME_DAYS", "TX_TIME_SECONDS", "TX_AMOUNT"],
    )

    if len(customer_transactions) > 0:
        customer_transactions["TX_DATETIME"] = pd.to_datetime(start_date) + \
            customer_transactions.TX_TIME_DAYS.apply(
                lambda x: datetime.timedelta(days=x)
            ) + \
            customer_transactions.TX_TIME_SECONDS.apply(
                lambda x: datetime.timedelta(seconds=x)
            )
        customer_transactions = customer_transactions[[
            "TX_DATETIME", "CUSTOMER_ID", "TERMINAL_ID",
            "TX_AMOUNT", "TX_TIME_SECONDS", "TX_TIME_DAYS",
        ]]

    return customer_transactions


def add_frauds(customer_profiles_table, terminal_profiles_table, transactions_df):
    transactions_df = transactions_df.copy()
    transactions_df["TX_FRAUD"] = 0
    transactions_df["TX_FRAUD_SCENARIO"] = 0

    # Scenario 1: Any transaction > 220 is fraud
    transactions_df.loc[transactions_df.TX_AMOUNT > 220, "TX_FRAUD"] = 1
    transactions_df.loc[transactions_df.TX_AMOUNT > 220, "TX_FRAUD_SCENARIO"] = 1
    nb_frauds_scenario_1 = transactions_df.TX_FRAUD.sum()
    logger.info(f"Number of frauds from scenario 1: {nb_frauds_scenario_1}")

    # Scenario 2: 2 random compromised terminals per day → 28-day fraud window
    for day in range(transactions_df.TX_TIME_DAYS.max()):
        compromised_terminals = terminal_profiles_table.TERMINAL_ID.sample(
            n=2, random_state=day
        )
        compromised_transactions = transactions_df[
            (transactions_df.TX_TIME_DAYS >= day)
            & (transactions_df.TX_TIME_DAYS < day + 28)
            & (transactions_df.TERMINAL_ID.isin(compromised_terminals))
        ]
        transactions_df.loc[compromised_transactions.index, "TX_FRAUD"] = 1
        transactions_df.loc[compromised_transactions.index, "TX_FRAUD_SCENARIO"] = 2

    nb_frauds_scenario_2 = transactions_df.TX_FRAUD.sum() - nb_frauds_scenario_1
    logger.info(f"Number of frauds from scenario 2: {nb_frauds_scenario_2}")

    # Scenario 3: 3 random compromised customers per day → 14-day fraud window, amount × 5
    for day in range(transactions_df.TX_TIME_DAYS.max()):
        compromised_customers = customer_profiles_table.CUSTOMER_ID.sample(
            n=3, random_state=day
        )
        compromised_transactions = transactions_df[
            (transactions_df.TX_TIME_DAYS >= day)
            & (transactions_df.TX_TIME_DAYS < day + 14)
            & (transactions_df.CUSTOMER_ID.isin(compromised_customers))
        ]
        nb_compromised = len(compromised_transactions)
        if nb_compromised > 0:
            random_selection = np.random.choice(
                nb_compromised, int(nb_compromised / 3), replace=False
            )
            compromised_transactions = compromised_transactions.iloc[random_selection]
            transactions_df.loc[compromised_transactions.index, "TX_AMOUNT"] *= 5
            transactions_df.loc[compromised_transactions.index, "TX_FRAUD"] = 1
            transactions_df.loc[compromised_transactions.index, "TX_FRAUD_SCENARIO"] = 3

    nb_frauds_scenario_3 = (
        transactions_df.TX_FRAUD.sum() - nb_frauds_scenario_1 - nb_frauds_scenario_2
    )
    logger.info(f"Number of frauds from scenario 3: {nb_frauds_scenario_3}")

    return transactions_df


def generate_dataset(
    n_customers=5000,
    n_terminals=10000,
    nb_days=183,
    start_date="2018-04-01",
    r=5,
    random_state=0,
):
    import time

    start_time = time.time()

    customer_profiles_table = generate_customer_profiles_table(n_customers, random_state)
    logger.info(f"Time to generate customer profiles: {time.time() - start_time:.3f}s")

    t = time.time()
    terminal_profiles_table = generate_terminal_profiles_table(n_terminals, random_state)
    logger.info(f"Time to generate terminal profiles: {time.time() - t:.3f}s")

    t = time.time()
    x_y_terminals = terminal_profiles_table[["x_terminal_id", "y_terminal_id"]].values.astype(float)
    customer_profiles_table["available_terminals"] = customer_profiles_table.apply(
        lambda x: get_list_terminals_within_radius(x, x_y_terminals=x_y_terminals, r=r),
        axis=1,
    )
    customer_profiles_table["nb_terminals"] = customer_profiles_table.available_terminals.apply(len)
    logger.info(f"Time to associate terminals to customers: {time.time() - t:.3f}s")

    t = time.time()
    transactions_df = customer_profiles_table.groupby("CUSTOMER_ID").apply(
        lambda x: generate_transactions_table(x.iloc[0], start_date=start_date, nb_days=nb_days)
    ).reset_index(drop=True)

    transactions_df = transactions_df.sort_values("TX_DATETIME").reset_index(drop=True)
    transactions_df.index.name = "TRANSACTION_ID"
    transactions_df = transactions_df.reset_index()
    logger.info(f"Time to generate transactions: {time.time() - t:.3f}s")

    t = time.time()
    transactions_df = add_frauds(
        customer_profiles_table, terminal_profiles_table, transactions_df
    )
    logger.info(f"Time to add frauds: {time.time() - t:.3f}s")

    logger.info(f"Total transactions: {len(transactions_df)}")
    logger.info(f"Fraud rate: {transactions_df.TX_FRAUD.mean():.4f}")

    return customer_profiles_table, terminal_profiles_table, transactions_df


def save_dataset(transactions_df, output_dir="./data/simulated", start_date="2018-04-01"):
    os.makedirs(output_dir, exist_ok=True)
    start_datetime = datetime.datetime.strptime(start_date, "%Y-%m-%d")

    for day in range(transactions_df.TX_TIME_DAYS.max() + 1):
        transactions_day = transactions_df[
            transactions_df.TX_TIME_DAYS == day
        ].sort_values("TX_TIME_SECONDS")

        date = start_datetime + datetime.timedelta(days=day)
        filename = date.strftime("%Y-%m-%d") + ".pkl"
        transactions_day.to_pickle(os.path.join(output_dir, filename))

    logger.info(f"Dataset saved to {output_dir} ({transactions_df.TX_TIME_DAYS.max() + 1} files)")


if __name__ == "__main__":
    logger.info("Generating fraud detection dataset...")
    customer_profiles_table, terminal_profiles_table, transactions_df = generate_dataset(
        n_customers=5000,
        n_terminals=10000,
        nb_days=183,
        start_date="2018-04-01",
        r=5,
        random_state=42,
    )
    save_dataset(transactions_df, output_dir="./data/simulated", start_date="2018-04-01")

    customer_profiles_table.to_pickle("./data/customer_profiles.pkl")
    terminal_profiles_table.to_pickle("./data/terminal_profiles.pkl")
    logger.info("Done.")
