# Assignment 10: Using Pinecone to Retrieve Top 3 Most Similar Product Records

## Overview
This assignment demonstrates how to use Pinecone vector database to store product embeddings and perform similarity search to find the most similar products based on a query.

## Prerequisites
Before running the script, you need to:

1. **Install Required Packages**
   ```bash
   pip install pinecone openai
   ```

2. **Set up API Keys**
   - Get Azure OpenAI API credentials
   - Get Pinecone API key from https://www.pinecone.io/
   - Update the environment variables in the script with your actual credentials

## Files
- `Assignment_10.py` - Main Python script implementing Pinecone similarity search

## Script Features
The script demonstrates the complete workflow:

1. **Client Initialization**: Sets up Pinecone and Azure OpenAI clients
2. **Index Management**: Creates or connects to a Pinecone index
3. **Data Preparation**: Defines sample product dataset with descriptions
4. **Smart Vector Management**: 
   - Checks if specific product vectors already exist using fetch() API
   - Automatically skips upsert when all vectors are already present
   - Saves API calls and processing time on subsequent runs
5. **Embedding Generation**: Creates embeddings using Azure OpenAI text-embedding-3-small (only when needed)
6. **Conditional Vector Upsert**: 
   - Upserts only when vectors are missing from the index
   - Avoids redundant operations and duplicate data
7. **Similarity Search**: Queries for top 3 most similar products
8. **Results Display**: Shows ranked results with similarity scores
9. **Additional Testing**: Demonstrates multiple query scenarios

## Sample Product Dataset
The script uses the following sample products:
- Red T-Shirt: Comfortable cotton t-shirt in bright red
- Blue Jeans: Stylish denim jeans with relaxed fit  
- Black Leather Jacket: Genuine leather jacket with classic style
- White Sneakers: Comfortable sneakers perfect for daily wear
- Green Hoodie: Warm hoodie made of organic cotton

## Expected Output

### First Run (Fresh Index):
```
Step 1: Initializing Pinecone client and Azure OpenAI embedding model...
Azure OpenAI client initialized successfully.
Pinecone client initialized successfully.

Step 2: Creating or connecting to Pinecone index...
Creating new index: product-similarity-index
Waiting for index to be ready...
Connected to index: product-similarity-index

Step 3: Preparing sample product dataset...
Product dataset contains 5 items:
  - prod1: Red T-Shirt
  - prod2: Blue Jeans
  - prod3: Black Leather Jacket
  - prod4: White Sneakers
  - prod5: Green Hoodie

Step 4: Generating embeddings and upserting vectors to Pinecone...
Current vectors in index: 0
Checking for existing product IDs: ['prod1', 'prod2', 'prod3', 'prod4', 'prod5']
Found existing product vectors: []
No matching product vectors found. Proceeding with fresh upsert...
Generating embeddings for products...
Generating embedding for: Red T-Shirt
Generating embedding for: Blue Jeans
Generating embedding for: Black Leather Jacket
Generating embedding for: White Sneakers
Generating embedding for: Green Hoodie
Upserting 5 vectors to Pinecone index...
Vectors upserted successfully.

### Second Run (Existing Vectors - Skip Upsert):
```
Step 1: Initializing Pinecone client and Azure OpenAI embedding model...
Azure OpenAI client initialized successfully.
Pinecone client initialized successfully.

Step 2: Creating or connecting to Pinecone index...
Index product-similarity-index already exists.
Connected to index: product-similarity-index

Step 3: Preparing sample product dataset...
Product dataset contains 5 items:
  - prod1: Red T-Shirt
  - prod2: Blue Jeans
  - prod3: Black Leather Jacket
  - prod4: White Sneakers
  - prod5: Green Hoodie

Step 4: Generating embeddings and upserting vectors to Pinecone...
Current vectors in index: 5
Checking for existing product IDs: ['prod1', 'prod2', 'prod3', 'prod4', 'prod5']
Found existing product vectors: ['prod1', 'prod4', 'prod5', 'prod3', 'prod2']
All product vectors already exist in index - SKIPPING UPSERT
   Products found: ['prod1', 'prod4', 'prod5', 'prod3', 'prod2']
Skipping vector generation and upsert...

Step 5: Performing similarity search...
Search query: 'clothing item for summer'

Step 6: Querying Pinecone index for top 3 similar products...

All results: {'matches': [{'id': 'prod1', 'score': 0.832456, 'metadata': {'title': 'Red T-Shirt', 'description': 'Comfortable cotton t-shirt in bright red'}}, {'id': 'prod4', 'score': 0.789123, 'metadata': {'title': 'White Sneakers', 'description': 'Comfortable sneakers perfect for daily wear'}}, {'id': 'prod2', 'score': 0.756789, 'metadata': {'title': 'Blue Jeans', 'description': 'Stylish denim jeans with relaxed fit'}}]}

============================================================
TOP 3 SIMILAR PRODUCTS FOR QUERY: 'clothing item for summer'
============================================================

1. Product ID: prod1
   Title: Red T-Shirt
   Description: Comfortable cotton t-shirt in bright red
   Similarity Score: 0.8325
   ----------------------------------------

2. Product ID: prod4
   Title: White Sneakers
   Description: Comfortable sneakers perfect for daily wear
   Similarity Score: 0.7891
   ----------------------------------------

3. Product ID: prod2
   Title: Blue Jeans
   Description: Stylish denim jeans with relaxed fit
   Similarity Score: 0.7568
   ----------------------------------------

============================================================
ADDITIONAL SIMILARITY SEARCH DEMONSTRATIONS
============================================================

Testing query: 'formal wear for business'
Top matches:
  1. Black Leather Jacket (Score: 0.8234)
  2. Blue Jeans (Score: 0.7456)
  3. Red T-Shirt (Score: 0.6789)

Testing query: 'casual footwear'
Top matches:
  1. White Sneakers (Score: 0.8567)
  2. Blue Jeans (Score: 0.7234)
  3. Green Hoodie (Score: 0.6890)

Testing query: 'warm winter clothing'
Top matches:
  1. Green Hoodie (Score: 0.8456)
  2. Black Leather Jacket (Score: 0.8123)
  3. Red T-Shirt (Score: 0.6789)

============================================================
ASSIGNMENT COMPLETED SUCCESSFULLY
============================================================

Cleaning up resources...
Script execution completed.
```

## Key Concepts Demonstrated

1. **Pinecone Client Initialization**: Setting up connection to Pinecone service
2. **Index Creation and Management**: Creating serverless indexes with proper configuration
3. **Smart Vector Existence Checking**: Using fetch() API to check for specific vector IDs
4. **Conditional Upsert Logic**: Automatically skip upsert when vectors already exist
5. **Vector Embeddings**: Generating embeddings using Azure OpenAI (only when needed)
6. **Similarity Search**: Querying for nearest neighbors using cosine similarity
7. **Top-K Retrieval**: Getting ranked results with similarity scores
8. **Metadata Handling**: Storing and retrieving additional product information
9. **Error Handling**: Proper exception handling for API operations
10. **Resource Management**: Clean setup and teardown of resources
11. **Performance Optimization**: Avoiding unnecessary API calls and operations

## Usage Notes

- The script uses dummy API keys that need to be replaced with actual credentials
- Embedding dimension is set to 1536 to match Azure OpenAI text-embedding-3-small model
- The script includes comprehensive error handling and logging
- Multiple test queries demonstrate different similarity search scenarios
- Results include both similarity scores and product metadata
- The script automatically detects existing vectors and skips upsert to save resources

## Intelligent Behavior

**First Run (Empty Index):**
- Creates new index and upserts all product vectors
- Generates embeddings for all 5 products
- Full initialization process

**Subsequent Runs (Vectors Exist):**
- Detects existing product vectors using fetch() API
- Automatically skips embedding generation and upsert
- Proceeds directly to similarity search
- Saves API calls, time, and cost

**Partial Data Scenarios:**
- If some vectors exist but others are missing, only missing vectors are upserted
- Maintains data consistency while optimizing performance

## Security Best Practices

- API keys should be stored as environment variables, not hardcoded
- Use proper authentication and authorization in production
- Implement rate limiting and retry logic for API calls
- Validate and sanitize input data before processing

## Performance Considerations

- Batch upsert operations for better performance with large datasets
- Use appropriate index specifications based on data size and query patterns
- Implement caching for frequently accessed embeddings
- Monitor index statistics and optimize as needed