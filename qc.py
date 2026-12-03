import sklearn
import scipy
import pandas as pd
import numpy as np

from DataCollector import DataCollecter
from LabOptimizer import LabOptimizer


if __name__ == "__main__":
    points_available= 1390
    minimum_allocation = 333
    name='super_dilation'

    current_budget = points_available + 6*minimum_allocation
    dc = DataCollecter(name=name)
    optimizer = LabOptimizer(name=name)

    current_state = ""

    while current_state.lower() != 'exit':
        current_state = input("Enter comma-separated values for lab1, lab2, lab3, lab4, lab5, lab6, target_value (or type 'exit' to finish): ")
        if current_state.lower() == 'suggest':
            print("Running optimization to suggest new allocations...")
            optimizer.train_model(overwrite_df=dc.collected_data)
            suggestion = optimizer.optimize(budget=current_budget, minimum_allocation=minimum_allocation)
            if minimum_allocation > 0:
                print(f"adjustments for minimums:")
                print(f"lab1: {suggestion.x[0] - minimum_allocation}, lab2: {suggestion.x[1] - minimum_allocation}, lab3: {suggestion.x[2] - minimum_allocation}, lab4: {suggestion.x[3] - minimum_allocation}, lab5: {suggestion.x[4] - minimum_allocation}, lab6: {suggestion.x[5] - minimum_allocation}")
        elif current_state.lower() != 'exit':
            try:
                values = [float(x.strip()) for x in current_state.split(',')]
                if len(values) != 7:
                    print("Please enter exactly 7 numeric values.")
                    continue
                new_data = pd.DataFrame([values], columns=dc.columns)
                dc.collected_data = pd.concat([dc.collected_data, new_data], ignore_index=True)
            except ValueError:
                print("Invalid input. Please enter numeric values only.")

    dc.write_data_source()
    print("Data collection and saving completed. Have a nice day!")