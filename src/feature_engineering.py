def select_features(df):
    return df.drop("price", axis=1), df["price"]
