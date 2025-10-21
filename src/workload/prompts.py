"""
Prompt templates for synthetic workload generation.

Provides coding-related prompts of varying lengths to simulate
realistic interactive coding assistant workloads.
"""

# Short prompts (50-200 tokens)
SHORT_PROMPTS = [
    "Write a Python function to reverse a string.",
    "Explain the difference between a list and a tuple in Python.",
    "How do I sort a dictionary by values in Python?",
    "Write a function to check if a number is prime.",
    "What is the time complexity of binary search?",
    "Implement a simple linked list node class in Python.",
    "How do I read a CSV file in pandas?",
    "Write a decorator that logs function execution time.",
    "Explain what a context manager is in Python.",
    "How do I handle exceptions in Python?",
]

# Medium prompts (200-500 tokens)
MEDIUM_PROMPTS = [
    """Write a Python function that implements bubble sort on a list of integers.
    Include:
    - Function signature with type hints
    - Docstring explaining the algorithm
    - In-place sorting
    - Return the sorted list
    Provide an example usage.""",
    
    """Explain how the quicksort algorithm works. Include:
    1. High-level description of the divide-and-conquer approach
    2. Pseudocode for the partition step
    3. Time complexity analysis (best, average, worst case)
    4. Space complexity
    5. When quicksort is preferred over other sorting algorithms""",
    
    """I have a pandas DataFrame with columns ['date', 'product', 'sales', 'region'].
    Write code to:
    1. Group by product and region
    2. Calculate total sales for each group
    3. Find the top 5 products by sales in each region
    4. Export results to CSV
    Include error handling and comments.""",
    
    """Write a Python class for a basic binary search tree. Include:
    - Node class with value, left, and right children
    - BST class with insert, search, and delete methods
    - In-order traversal method
    - Type hints and docstrings
    Explain the time complexity of each operation.""",
    
    """Debug this Python code that's supposed to find duplicates in a list:
    ```python
    def find_duplicates(lst):
        seen = set()
        duplicates = []
        for item in lst:
            if item in seen:
                duplicates.append(item)
            seen.add(item)
        return duplicates
    ```
    The code returns duplicates multiple times if they appear more than twice. Fix it.""",
]

# Long prompts for straggler triggers (1500-3000+ tokens)
LONG_CODE_CONTEXT = '''
"""Given the following Python codebase for a simple web scraper:

```python
import requests
from bs4 import BeautifulSoup
import json
from typing import List, Dict, Optional
from dataclasses import dataclass
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class Product:
    name: str
    price: float
    url: str
    rating: Optional[float] = None
    reviews_count: Optional[int] = None

class WebScraper:
    def __init__(self, base_url: str, headers: Optional[Dict] = None):
        self.base_url = base_url
        self.headers = headers or {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        self.session = requests.Session()
    
    def fetch_page(self, url: str) -> Optional[str]:
        try:
            response = self.session.get(url, headers=self.headers, timeout=10)
            response.raise_for_status()
            return response.text
        except requests.RequestException as e:
            logger.error(f"Failed to fetch {url}: {e}")
            return None
    
    def parse_product(self, html: str) -> List[Product]:
        soup = BeautifulSoup(html, 'html.parser')
        products = []
        
        for item in soup.find_all('div', class_='product-item'):
            try:
                name = item.find('h3', class_='product-name').text.strip()
                price_text = item.find('span', class_='price').text.strip()
                price = float(price_text.replace('$', '').replace(',', ''))
                url = item.find('a', class_='product-link')['href']
                
                rating_elem = item.find('span', class_='rating')
                rating = float(rating_elem.text) if rating_elem else None
                
                reviews_elem = item.find('span', class_='reviews-count')
                reviews = int(reviews_elem.text.split()[0]) if reviews_elem else None
                
                products.append(Product(
                    name=name,
                    price=price,
                    url=url,
                    rating=rating,
                    reviews_count=reviews
                ))
            except (AttributeError, ValueError, KeyError) as e:
                logger.warning(f"Failed to parse product: {e}")
                continue
        
        return products
    
    def scrape_category(self, category: str, max_pages: int = 5) -> List[Product]:
        all_products = []
        
        for page in range(1, max_pages + 1):
            url = f"{self.base_url}/category/{category}?page={page}"
            logger.info(f"Scraping page {page} of {category}")
            
            html = self.fetch_page(url)
            if not html:
                break
            
            products = self.parse_product(html)
            all_products.extend(products)
            
            if not products:
                logger.info(f"No more products found on page {page}")
                break
        
        return all_products
    
    def export_to_json(self, products: List[Product], filename: str):
        data = [{'name': p.name, 'price': p.price, 'url': p.url, 
                 'rating': p.rating, 'reviews_count': p.reviews_count} 
                for p in products]
        
        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Exported {len(products)} products to {filename}")

def main():
    scraper = WebScraper("https://example-shop.com")
    products = scraper.scrape_category("electronics", max_pages=3)
    scraper.export_to_json(products, "products.json")
    print(f"Scraped {len(products)} products")

if __name__ == "__main__":
    main()
```

Refactor this code to follow SOLID principles and add the following improvements:
1. Separate concerns: Create distinct classes for fetching, parsing, and exporting
2. Add retry logic with exponential backoff for network requests
3. Implement rate limiting to avoid overwhelming the server
4. Add caching to avoid re-fetching the same pages
5. Create abstract base classes for parsers to support multiple website structures
6. Add comprehensive error handling and logging
7. Write type hints for all methods
8. Add docstrings following Google style
9. Make the code testable by injecting dependencies
10. Add a configuration class for scraper settings

Provide the refactored code with detailed explanations for each change."""
'''

def get_prompt_by_length(target_tokens: int, is_trigger: bool) -> str:
    """Get a prompt that approximately matches the target token count.
    
    Args:
        target_tokens: Desired prompt length in tokens
        is_trigger: If True, return long refactoring prompt
    
    Returns:
        Prompt string
    
    Note:
        Actual tokenization may vary. This is an approximation based on
        ~1.3 tokens per word for English text.
    """
    if is_trigger or target_tokens > 1500:
        # Return long code refactoring task
        return LONG_CODE_CONTEXT
    elif target_tokens < 200:
        # Return short prompt
        import random
        return random.choice(SHORT_PROMPTS)
    else:
        # Return medium prompt
        import random
        return random.choice(MEDIUM_PROMPTS)
