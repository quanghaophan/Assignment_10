# Assignment 10: Using Pinecone to Retrieve Top 3 Most Similar Product Records
# Author: HaoPQ1
# Date: November 5, 2025
# Description: This script demonstrates how to use Pinecone vector database to store 
# product embeddings and perform similarity search to find the most similar products.

# Required packages: pip install pinecone openai

from pinecone import Pinecone, ServerlessSpec
from openai import AzureOpenAI
import os
import time

def main():
    """
    Main function that demonstrates Pinecone similarity search for product recommendations.
    """
    
    # Step 1: Initialize environment variables and clients
    print("Step 1: Initializing Pinecone client and Azure OpenAI embedding model...")
    
    # Set up Azure OpenAI credentials
    # Note: In production, these should be set as environment variables for security
    os.environ["AZURE_OPENAI_ENDPOINT"] = "your-azure-endpoint-here"
    os.environ["AZURE_OPENAI_API_KEY"] = "your-azure-api-key-here"
    os.environ["AZURE_DEPLOYMENT_NAME"] = "text-embedding-3-small"
    
    # Set up Pinecone API key
    # Get your Pinecone API key from https://www.pinecone.io/
    os.environ["PINECONE_API_KEY"] = "your-pinecone-api-key-here"
    
    # Initialize Azure OpenAI client for embeddings
    try:
        client = AzureOpenAI(
            api_version="2024-07-01-preview",
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        )
        print("Azure OpenAI client initialized successfully.")
    except Exception as e:
        print(f"Error initializing Azure OpenAI client: {e}")
        return
    
    # Initialize Pinecone client
    try:
        pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
        print("Pinecone client initialized successfully.")
    except Exception as e:
        print(f"Error initializing Pinecone client: {e}")
        return
    
    # Step 2: Create or connect to Pinecone index
    print("\nStep 2: Creating or connecting to Pinecone index...")
    
    index_name = "product-similarity-index"
    
    try:
        # Check if index already exists
        existing_indexes = [index["name"] for index in pc.list_indexes()]
        
        if index_name not in existing_indexes:
            print(f"Creating new index: {index_name}")
            pc.create_index(
                name=index_name,
                dimension=1536,  # Dimension matches text-embedding-3-small output size
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
            # Wait for index to be ready
            print("Waiting for index to be ready...")
            time.sleep(10)
        else:
            print(f"Index {index_name} already exists.")
        
        # Connect to the index
        index = pc.Index(index_name)
        print(f"Connected to index: {index_name}")
        
    except Exception as e:
        print(f"Error creating or connecting to index: {e}")
        return
    
    # Step 3: Define sample product dataset
    print("\nStep 3: Preparing sample product dataset...")
    
    products = [
        {"id": "prod1", "title": "Red T-Shirt", "description": "Comfortable cotton t-shirt in bright red"},
        {"id": "prod2", "title": "Blue Jeans", "description": "Stylish denim jeans with relaxed fit"},
        {"id": "prod3", "title": "Black Leather Jacket", "description": "Genuine leather jacket with classic style"},
        {"id": "prod4", "title": "White Sneakers", "description": "Comfortable sneakers perfect for daily wear"},
        {"id": "prod5", "title": "Green Hoodie", "description": "Warm hoodie made of organic cotton"},
    ]
    
    print(f"Product dataset contains {len(products)} items:")
    for product in products:
        print(f"  - {product['id']}: {product['title']}")
    
    # Step 4: Helper function to generate embeddings
    def get_embedding(text):
        """
        Generate embedding for given text using Azure OpenAI.
        
        Args:
            text (str): Input text to embed
            
        Returns:
            list: Embedding vector
        """
        try:
            response = client.embeddings.create(
                input=text, 
                model=os.getenv("AZURE_DEPLOYMENT_NAME")
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"Error generating embedding for text '{text}': {e}")
            return None
    
    # Step 5: Generate embeddings and upsert vectors to Pinecone
    print("\nStep 4: Generating embeddings and upserting vectors to Pinecone...")
    
    # Check if specific product vectors already exist in the index
    try:
        stats = index.describe_index_stats()
        total_vectors = stats.total_vector_count
        print(f"Current vectors in index: {total_vectors}")
        
        # Check if our specific product IDs exist
        product_ids = [p["id"] for p in products]
        print(f"Checking for existing product IDs: {product_ids}")
        
        # Query for existing vectors by ID
        existing_ids = []
        try:
            # Fetch vectors by ID to check if they exist
            fetch_result = index.fetch(ids=product_ids)
            existing_ids = list(fetch_result.vectors.keys())
            print(f"Found existing product vectors: {existing_ids}")
        except Exception as fetch_error:
            print(f"Could not fetch existing vectors: {fetch_error}")
        
        # Check if should skip upsert based on existing vectors
        should_skip_upsert = False
        if len(existing_ids) == len(products):
            print("All product vectors already exist in index - SKIPPING UPSERT")
            print("   Products found:", existing_ids)
            should_skip_upsert = True
        elif len(existing_ids) > 0:
            missing_ids = [pid for pid in product_ids if pid not in existing_ids]
            print(f"Some vectors exist, missing: {missing_ids}")
            print("Proceeding with upsert to add missing vectors...")
        else:
            print("No matching product vectors found. Proceeding with fresh upsert...")
            
    except Exception as e:
        print(f"Could not check index stats: {e}")
        print("Proceeding with upsert...")
    
    vectors = []
    
    # Skip embedding generation if we're skipping upsert
    if should_skip_upsert:
        print("Skipping vector generation and upsert...")
    else:
        print("Generating embeddings for products...")
    
    for product in products:
        if not should_skip_upsert:
            # Create combined text for better embedding (title + description)
            combined_text = f"{product['title']} - {product['description']}"
            
            print(f"Generating embedding for: {product['title']}")
            embedding = get_embedding(combined_text)
            
            if embedding:
                vectors.append((product["id"], embedding, {"title": product["title"], "description": product["description"]}))
            else:
                print(f"Failed to generate embedding for {product['title']}")
    
    if not should_skip_upsert:
        if not vectors:
            print("No vectors generated. Exiting.")
            return
        
        try:
            # Upsert vectors to Pinecone index
            print(f"Upserting {len(vectors)} vectors to Pinecone index...")
            index.upsert(vectors)
            print("Vectors upserted successfully.")
            
            # Wait for upserts to be processed
            time.sleep(2)
            
        except Exception as e:
            print(f"Error upserting vectors: {e}")
            return
    
    # Step 6: Prepare query and perform similarity search
    print("\nStep 5: Performing similarity search...")
    
    # Define search query
    query = "clothing item for summer"
    print(f"Search query: '{query}'")
    
    # Generate embedding for query
    query_embedding = get_embedding(query)
    
    if not query_embedding:
        print("Failed to generate query embedding. Exiting.")
        return
    
    # Step 7: Query Pinecone index for top 3 most similar vectors
    print("\nStep 6: Querying Pinecone index for top 3 similar products...")
    
    top_k = 3
    
    try:
        results = index.query(
            vector=query_embedding, 
            top_k=top_k,
            include_metadata=True  # Include metadata to get product details
        )
        
        print(f"\nAll results: {results}")
        
    except Exception as e:
        print(f"Error querying index: {e}")
        return
    
    # Step 8: Display results
    print(f"\n{'='*60}")
    print(f"TOP {top_k} SIMILAR PRODUCTS FOR QUERY: '{query}'")
    print(f"{'='*60}")
    
    if results.matches:
        for i, match in enumerate(results.matches, 1):
            product_id = match.id
            score = match.score
            
            # Get product details from metadata or original dataset
            if hasattr(match, 'metadata') and match.metadata:
                title = match.metadata.get('title', 'Unknown')
                description = match.metadata.get('description', 'No description')
            else:
                # Fallback to original dataset
                product = next((p for p in products if p["id"] == product_id), None)
                if product:
                    title = product['title']
                    description = product['description']
                else:
                    title = 'Unknown Product'
                    description = 'No description available'
            
            print(f"\n{i}. Product ID: {product_id}")
            print(f"   Title: {title}")
            print(f"   Description: {description}")
            print(f"   Similarity Score: {score:.4f}")
            print(f"   {'-'*40}")
    else:
        print("No similar products found.")
    
    # Step 9: Additional demonstration with different queries
    print(f"\n{'='*60}")
    print("ADDITIONAL SIMILARITY SEARCH DEMONSTRATIONS")
    print(f"{'='*60}")
    
    # Additional test queries
    test_queries = [
        "formal wear for business",
        "casual footwear",
        "warm winter clothing"
    ]
    
    for test_query in test_queries:
        print(f"\nTesting query: '{test_query}'")
        
        test_embedding = get_embedding(test_query)
        if test_embedding:
            test_results = index.query(
                vector=test_embedding,
                top_k=3,
                include_metadata=True
            )
            
            print("Top matches:")
            for i, match in enumerate(test_results.matches[:3], 1):
                if hasattr(match, 'metadata') and match.metadata:
                    title = match.metadata.get('title', 'Unknown')
                else:
                    product = next((p for p in products if p["id"] == match.id), None)
                    title = product['title'] if product else 'Unknown'
                
                print(f"  {i}. {title} (Score: {match.score:.4f})")
    
    print(f"\n{'='*60}")
    print("ASSIGNMENT COMPLETED SUCCESSFULLY")
    print(f"{'='*60}")
    
    # Step 10: Cleanup and resource management
    print("\nCleaning up resources...")
    
    # Note: In production, you might want to delete the index if it's temporary
    # Uncomment the following lines if you want to clean up the index
    # try:
    #     pc.delete_index(index_name)
    #     print(f"Index {index_name} deleted successfully.")
    # except Exception as e:
    #     print(f"Error deleting index: {e}")
    
    print("Script execution completed.")

if __name__ == "__main__":
    """
    Main execution block.
    
    This script demonstrates the complete workflow of:
    1. Initializing Pinecone and Azure OpenAI clients
    2. Creating/connecting to a Pinecone index
    3. Generating embeddings for product data
    4. Upserting vectors to the index
    5. Performing similarity search queries
    6. Displaying top-k similar results
    7. Resource management and cleanup
    
    Note: Before running this script, make sure to:
    - Install required packages: pip install pinecone openai
    - Set up your Azure OpenAI and Pinecone API credentials
    - Replace placeholder API keys and endpoints with actual values
    """
    main()