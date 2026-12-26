import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/raw/data.csv")
print("Shape (rows, columns):", df.shape)
print("\nColumns:\n", list(df.columns))
print("\nFirst 5 rows:\n", df.head())
print("\nMissing values:", int(df.isna().sum().sum()))

num = df.select_dtypes(include="number")
print("\nNumeric columns:", num.shape[1])
print(num.describe().T[["min", "max"]])

for col in df.select_dtypes(include="object").columns:
    counts = df[col].value_counts()
    print(f"\n--- {col} ---\n{counts}")
    counts.plot(kind="bar", title=col)
    plt.tight_layout()
    plt.savefig("class_balance_" + str(col).replace(" ", "_") + ".png")
    plt.close()