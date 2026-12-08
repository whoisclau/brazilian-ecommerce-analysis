import kagglehub

# Download the Olist dataset
path = kagglehub.dataset_download("olistbr/brazilian-ecommerce")

# Display the location of the downloaded files
print("Path to dataset files:", path)