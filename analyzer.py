import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

class DataAnalyzer:
    def __init__(self, filepath):
        """Initialize the analyzer with a CSV file"""
        self.df = pd.read_csv(filepath)
        print(f"Loaded data: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
    
    def show_basic_stats(self):
        """Display basic statistical information"""
        print("\nBasic Statistics:")
        print(self.df.describe())
        print("\nData Types:")
        print(self.df.dtypes)
        print("\nMissing Values:")
        print(self.df.isnull().sum())
    
    def clean_data(self):
        """Clean the dataset by handling missing values"""
        self.df = self.df.dropna()
        print(f"Data cleaned. New shape: {self.df.shape}")
    
    def visualize_distribution(self, column_name):
        """Create a histogram for a specific column"""
        plt.figure(figsize=(10, 6))
        plt.hist(self.df[column_name], bins=30, edgecolor='black')
        plt.title(f'Distribution of {column_name}')
        plt.xlabel(column_name)
        plt.ylabel('Frequency')
        plt.show()
    
    def correlation_matrix(self):
        """Display correlation matrix for numerical columns"""
        numeric_df = self.df.select_dtypes(include=[np.number])
        correlation = numeric_df.corr()
        print("\nCorrelation Matrix:")
        print(correlation)
        return correlation

if __name__ == "__main__":
    # Example usage
    analyzer = DataAnalyzer('data.csv')
    analyzer.show_basic_stats()
    analyzer.clean_data()
    analyzer.correlation_matrix()
