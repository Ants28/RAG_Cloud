"""
Production-Ready RAG System with Cohere & Pinecone
Rate-limited to 100 requests/minute (Cohere free tier)
"""

import os
import logging
import time
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
from pathlib import Path

import cohere
import google.generativeai as genai
from pinecone import Pinecone, ServerlessSpec
from flask import Flask, request, jsonify
from flask_cors import CORS
from functools import lru_cache
import tiktoken

from dotenv import load_dotenv

load_dotenv()

# ============================================================================
# Configuration
# ============================================================================

@dataclass
class RAGConfig:
    """Centralized configuration"""
    # API Keys
    cohere_api_key: str = os.getenv('COHERE_API_KEY', '')
    gemini_api_key: str = os.getenv('GEMINI_API_KEY', '')
    pinecone_api_key: str = os.getenv('PINECONE_API_KEY', '')
    
    # Index settings
    index_name: str = os.getenv('PINECONE_INDEX', 'production-rag')
    embedding_dimension: int = 1024  # Cohere uses 1024
    pinecone_cloud: str = os.getenv('PINECONE_CLOUD', 'aws')
    pinecone_region: str = os.getenv('PINECONE_REGION', 'us-east-1')
    
    # Chunking settings
    chunk_size: int = int(os.getenv('CHUNK_SIZE', '600'))
    chunk_overlap: int = int(os.getenv('CHUNK_OVERLAP', '50'))
    
    # Retrieval settings
    top_k: int = int(os.getenv('TOP_K', '3'))
    similarity_threshold: float = float(os.getenv('SIMILARITY_THRESHOLD', '0.7'))
    
    # Generation settings
    temperature: float = float(os.getenv('TEMPERATURE', '0.3'))
    max_output_tokens: int = int(os.getenv('MAX_OUTPUT_TOKENS', '1024'))
    
    # Performance
    cache_size: int = 32
    batch_size: int = int(os.getenv('BATCH_SIZE', '25'))


# ============================================================================
# Rate Limiter
# ============================================================================

class RateLimiter:
    """Rate limiter: 100 requests per minute"""
    
    def __init__(self, max_per_minute=60):
        self.max_per_minute = max_per_minute
        self.requests = []
    
    def wait_if_needed(self):
        """Wait if we've hit rate limit"""
        now = time.time()
        
        # Remove requests older than 1 minute
        self.requests = [req_time for req_time in self.requests if now - req_time < 60]
        
        # If at limit, wait
        if len(self.requests) >= self.max_per_minute:
            oldest_request = min(self.requests)
            wait_time = 60 - (now - oldest_request) + 1  # +1 for safety
            if wait_time > 0:
                logger.info(f"⏳ Rate limit reached. Waiting {wait_time:.1f}s...")
                time.sleep(wait_time)
                self.requests = []  # Clear after waiting
        
        # Record this request
        self.requests.append(time.time())


# ============================================================================
# Logging Setup
# ============================================================================

logging.basicConfig(
    level=os.getenv('LOG_LEVEL', 'INFO'),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# Document Processing
# ============================================================================

class DocumentChunker:
    """Smart document chunking with overlap"""
    
    def __init__(self, config: RAGConfig):
        self.config = config
        self.encoding = tiktoken.get_encoding("cl100k_base")
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text"""
        return len(self.encoding.encode(text))
    
    def chunk_text(self, text: str, metadata: Dict = None) -> List[Dict]:
        """Split text into overlapping chunks with metadata"""
        chunks = []
        sentences = text.replace('\n', ' ').split('. ')
        
        current_chunk = []
        current_tokens = 0
        
        for sentence in sentences:
            sentence = sentence.strip() + '.'
            tokens = self.count_tokens(sentence)
            
            if current_tokens + tokens > self.config.chunk_size and current_chunk:
                chunk_text = ' '.join(current_chunk)
                chunks.append({
                    'text': chunk_text,
                    'tokens': current_tokens,
                    'metadata': metadata or {}
                })
                
                overlap_text = ' '.join(current_chunk[-2:])
                current_chunk = current_chunk[-2:] if len(current_chunk) >= 2 else []
                current_tokens = self.count_tokens(overlap_text)
            
            current_chunk.append(sentence)
            current_tokens += tokens
        
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            chunks.append({
                'text': chunk_text,
                'tokens': current_tokens,
                'metadata': metadata or {}
            })
        
        logger.debug(f"Created {len(chunks)} chunks from document")
        return chunks


# ============================================================================
# Embedding with Cohere + Rate Limiting
# ============================================================================

class EmbeddingService:
    """Handles embeddings with Cohere + rate limiting"""
    
    def __init__(self, config: RAGConfig):
        self.config = config
        self.co = cohere.Client(config.cohere_api_key)
        self.rate_limiter = RateLimiter(max_per_minute=60)
        self._embed_cache = {}
    
    def _cache_key(self, text: str) -> str:
        """Generate cache key for text"""
        return hashlib.md5(text.encode()).hexdigest()
    
    @lru_cache(maxsize=32)
    def embed_query(self, text: str) -> List[float]:
        """Embed query text with rate limiting"""
        self.rate_limiter.wait_if_needed()
        
        try:
            response = self.co.embed(
                texts=[text],
                model='embed-english-v3.0',
                input_type='search_query'
            )
            return response.embeddings[0]
        except Exception as e:
            logger.error(f"Query embedding error: {e}")
            raise
    
    def embed_document(self, text: str) -> List[float]:
        """Embed document text with rate limiting"""
        cache_key = self._cache_key(text)
        
        if cache_key in self._embed_cache:
            return self._embed_cache[cache_key]
        
        self.rate_limiter.wait_if_needed()
        
        try:
            response = self.co.embed(
                texts=[text],
                model='embed-english-v3.0',
                input_type='search_document'
            )
            embedding = response.embeddings[0]
            self._embed_cache[cache_key] = embedding
            return embedding
        except Exception as e:
            logger.error(f"Document embedding error: {e}")
            raise


class VectorStore:
    """Pinecone vector store manager"""
    
    def __init__(self, config: RAGConfig, embedding_service: EmbeddingService):
        self.config = config
        self.embedding_service = embedding_service
        self.pc = Pinecone(api_key=config.pinecone_api_key)
        self.index = self._initialize_index()
    
    def _initialize_index(self):
        """Create or connect to Pinecone index"""
        try:
            if self.config.index_name not in self.pc.list_indexes().names():
                logger.info(f"Creating new index: {self.config.index_name}")
                self.pc.create_index(
                    name=self.config.index_name,
                    dimension=self.config.embedding_dimension,
                    metric='cosine',
                    spec=ServerlessSpec(
                        cloud=self.config.pinecone_cloud,
                        region=self.config.pinecone_region
                    )
                )
                time.sleep(10)
            
            index = self.pc.Index(self.config.index_name)
            logger.info(f"Connected to index: {self.config.index_name}")
            return index
        except Exception as e:
            logger.error(f"Index initialization error: {e}")
            raise
    
    def add_documents(self, chunks: List[Dict], namespace: str = "") -> int:
        """Add document chunks sequentially with rate limiting"""
        if not chunks:
            return 0
        
        logger.info(f"Indexing {len(chunks)} chunks with rate limiting...")
        start_time = time.time()
        
        vectors = []
        successful = 0
        
        for i, chunk in enumerate(chunks):
            try:
                # Embed one at a time with rate limiting
                embedding = self.embedding_service.embed_document(chunk['text'])
                
                vector_id = f"{namespace}_{i}_{int(time.time())}_{hash(chunk['text']) % 10000}"
                vectors.append({
                    "id": vector_id,
                    "values": embedding,
                    "metadata": {
                        "text": chunk['text'],
                        "tokens": chunk['tokens'],
                        "created_at": datetime.now().isoformat(),
                        **chunk.get('metadata', {})
                    }
                })
                
                successful += 1
                
                # Progress indicator
                if (i + 1) % 10 == 0:
                    logger.info(f"  Embedded {i + 1}/{len(chunks)} chunks...")
                
                # Batch upsert
                if len(vectors) >= self.config.batch_size:
                    self.index.upsert(vectors=vectors, namespace=namespace)
                    logger.info(f"  Upserted batch of {len(vectors)} vectors")
                    vectors = []
                    
            except Exception as e:
                logger.error(f"Error processing chunk {i}: {e}")
                continue
        
        # Upsert remaining
        if vectors:
            self.index.upsert(vectors=vectors, namespace=namespace)
            logger.info(f"  Upserted final batch of {len(vectors)} vectors")
        
        duration = time.time() - start_time
        logger.info(f"✓ Indexed {successful}/{len(chunks)} chunks in {duration:.1f}s")
        
        return successful
    
    def search(self, query: str, namespace: str = "", filter_dict: Dict = None) -> List[Dict]:
        """Search for relevant documents"""
        try:
            query_embedding = self.embedding_service.embed_query(query)
            
            results = self.index.query(
                vector=query_embedding,
                top_k=self.config.top_k,
                include_metadata=True,
                namespace=namespace,
                filter=filter_dict
            )
            
            filtered_results = [
                {
                    'text': match['metadata']['text'],
                    'score': match['score'],
                    'metadata': match['metadata']
                }
                for match in results['matches']
                if match['score'] >= self.config.similarity_threshold
            ]
            
            logger.debug(f"Found {len(filtered_results)} relevant chunks")
            return filtered_results
            
        except Exception as e:
            logger.error(f"Search error: {e}")
            raise
    
    def get_stats(self, namespace: str = "") -> Dict:
        """Get index statistics"""
        try:
            stats = self.index.describe_index_stats()
            return {
                'total_vectors': stats.total_vector_count,
                'dimension': stats.dimension,
                'namespaces': stats.namespaces
            }
        except Exception as e:
            logger.error(f"Stats error: {e}")
            return {}


# ============================================================================
# Generation with Gemini
# ============================================================================

class GenerationService:
    """Handles response generation with Gemini"""
    
    def __init__(self, config: RAGConfig):
        self.config = config
        genai.configure(api_key=config.gemini_api_key)
        self.model = genai.GenerativeModel('gemini-2.0-flash')
    
    def _format_chat_history(self, history: List[Dict]) -> str:
        """Format conversation history"""
        if not history:
            return ""
        
        formatted = "Previous conversation:\n"
        for msg in history[-5:]:
            role = msg.get('role', 'user')
            content = msg.get('content', '')
            formatted += f"{role.capitalize()}: {content}\n"
        
        return formatted + "\n"
    
    def generate_response(
        self, 
        query: str, 
        context_chunks: List[Dict],
        chat_history: List[Dict] = None,
        system_prompt: Optional[str] = None
    ) -> Tuple[str, Dict]:
        """Generate response with context and history"""
        
        context = "\n\n".join([
            f"[Source {i+1}] (Relevance: {chunk['score']:.2f})\n{chunk['text']}"
            for i, chunk in enumerate(context_chunks)
        ])
        
        history_text = self._format_chat_history(chat_history) if chat_history else ""
        
        default_system = """You are a helpful AI assistant. Answer questions based on the provided context and conversation history.

Guidelines:
- Use the context to provide accurate answers
- Reference previous messages when relevant
- Cite sources using [Source N] notation
- If context doesn't contain the answer, say so clearly
- Be conversational and remember earlier discussion"""
        
        prompt = f"""{system_prompt or default_system}

{history_text}Context from knowledge base:
{context}

Current question: {query}

Answer:"""
        
        try:
            response = self.model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=self.config.temperature,
                    max_output_tokens=self.config.max_output_tokens,
                )
            )
            
            metadata = {
                'sources_used': len(context_chunks),
                'avg_relevance': sum(c['score'] for c in context_chunks) / len(context_chunks) if context_chunks else 0,
                'has_history': bool(chat_history),
                'history_length': len(chat_history) if chat_history else 0
            }
            
            return response.text, metadata
            
        except Exception as e:
            logger.error(f"Generation error: {e}")
            raise


# ============================================================================
# Main RAG System
# ============================================================================

class RAGSystem:
    """Main RAG orchestrator"""
    
    def __init__(self, config: RAGConfig = None):
        self.config = config or RAGConfig()
        
        self.chunker = DocumentChunker(self.config)
        self.embedding_service = EmbeddingService(self.config)
        self.vector_store = VectorStore(self.config, self.embedding_service)
        self.generation_service = GenerationService(self.config)
        
        logger.info("RAG System initialized (Cohere embeddings with rate limiting)")
    
    def index_document(
        self, 
        text: str, 
        metadata: Dict = None,
        namespace: str = ""
    ) -> Dict:
        """Index a new document"""
        start_time = time.time()
        
        try:
            chunks = self.chunker.chunk_text(text, metadata)
            count = self.vector_store.add_documents(chunks, namespace)
            
            duration = time.time() - start_time
            
            return {
                'success': True,
                'chunks_created': len(chunks),
                'vectors_added': count,
                'duration_seconds': duration
            }
            
        except Exception as e:
            logger.error(f"Indexing error: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def query(
        self,
        question: str,
        chat_history: List[Dict] = None,
        namespace: str = "",
        filter_dict: Dict = None,
        system_prompt: Optional[str] = None
    ) -> Dict:
        """Query with conversation history support"""
        start_time = time.time()
        
        try:
            relevant_chunks = self.vector_store.search(
                question, 
                namespace=namespace,
                filter_dict=filter_dict
            )
            
            if not relevant_chunks:
                return {
                    'success': True,
                    'answer': "I couldn't find any relevant information to answer your question.",
                    'sources': [],
                    'metadata': {'duration_seconds': time.time() - start_time}
                }
            
            answer, gen_metadata = self.generation_service.generate_response(
                question,
                relevant_chunks,
                chat_history,
                system_prompt
            )
            
            duration = time.time() - start_time
            
            return {
                'success': True,
                'answer': answer,
                'sources': relevant_chunks,
                'metadata': {
                    **gen_metadata,
                    'duration_seconds': duration,
                    'query': question
                }
            }
            
        except Exception as e:
            logger.error(f"Query error: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def get_system_stats(self) -> Dict:
        """Get system statistics"""
        return {
            'index_stats': self.vector_store.get_stats(),
            'config': {
                'chunk_size': self.config.chunk_size,
                'top_k': self.config.top_k,
                'similarity_threshold': self.config.similarity_threshold,
                'embedding_model': 'cohere/embed-english-v3.0',
                'generation_model': 'gemini-pro',
                'rate_limit': '100 requests/minute'
            }
        }


# ============================================================================
# Flask API
# ============================================================================

app = Flask(__name__)
CORS(app)
rag_system = None


@app.before_request
def initialize_rag():
    global rag_system
    if rag_system is None:
        rag_system = RAGSystem()


@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'version': '1.0.0-cohere-ratelimited'
    })


@app.route('/stats', methods=['GET'])
def get_stats():
    try:
        stats = rag_system.get_system_stats()
        return jsonify(stats)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/index', methods=['POST'])
def index_document():
    try:
        data = request.json
        
        if not data or 'text' not in data:
            return jsonify({'error': 'Missing required field: text'}), 400
        
        result = rag_system.index_document(
            text=data['text'],
            metadata=data.get('metadata', {}),
            namespace=data.get('namespace', '')
        )
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Index endpoint error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/query', methods=['POST'])
def query():
    try:
        data = request.json
        
        if not data or 'question' not in data:
            return jsonify({'error': 'Missing required field: question'}), 400
        
        result = rag_system.query(
            question=data['question'],
            chat_history=data.get('chat_history', []),
            namespace=data.get('namespace', ''),
            filter_dict=data.get('filter'),
            system_prompt=data.get('system_prompt')
        )
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Query endpoint error: {e}")
        return jsonify({'error': str(e)}), 500


# ============================================================================
# Bulk Indexing with Rate Limiting
# ============================================================================

def index_documents_from_directory(documents_dir: str = "/app/documents") -> Dict:
    """Bulk index with proper rate limiting (100/min)"""
    from pathlib import Path
    
    logger.info("="*60)
    logger.info("BULK INDEXING - Rate Limited (100 requests/min)")
    logger.info("="*60)
    
    documents_path = Path(documents_dir)
    
    if not documents_path.exists() or not any(documents_path.iterdir()):
        logger.warning("⚠ No documents found")
        return {'total': 0, 'successful': 0, 'failed': 0}
    
    logger.info("Initializing RAG system...")
    rag = RAGSystem()
    
    indexed = 0
    failed = 0
    total_chunks = 0
    extensions = ['.txt', '.md', '.json']
    
    start_time = time.time()
    
    for ext in extensions:
        files = list(documents_path.rglob(f'*{ext}'))
        if files:
            logger.info(f"Found {len(files)} {ext} files")
        
        for filepath in files:
            try:
                logger.info(f"📄 Processing: {filepath.name}")
                
                with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
                
                if not content.strip():
                    logger.warning(f"  Skipping empty file")
                    continue
                
                result = rag.index_document(
                    text=content,
                    metadata={
                        'filename': filepath.name,
                        'filepath': str(filepath.relative_to(documents_path)),
                        'extension': ext
                    }
                )
                
                if result.get('success'):
                    indexed += 1
                    chunks = result.get('chunks_created', 0)
                    total_chunks += chunks
                    duration = result.get('duration_seconds', 0)
                    logger.info(f"  ✓ {chunks} chunks in {duration:.1f}s\n")
                else:
                    failed += 1
                    error = result.get('error', 'Unknown')
                    logger.error(f"  ✗ Failed: {error}\n")
                
                del content
                    
            except Exception as e:
                failed += 1
                logger.error(f"  ✗ Error: {e}\n")
    
    total_duration = time.time() - start_time
    
    logger.info("="*60)
    logger.info(f"INDEXING COMPLETE")
    logger.info(f"Files: {indexed} successful, {failed} failed")
    logger.info(f"Chunks: {total_chunks} total")
    logger.info(f"Time: {total_duration:.1f}s ({total_chunks/total_duration:.1f} chunks/sec)")
    logger.info("="*60)
    
    return {
        'total_files': indexed + failed,
        'successful': indexed,
        'failed': failed,
        'total_chunks': total_chunks,
        'duration_seconds': total_duration
    }


if __name__ == '__main__':
    import sys
    import subprocess
    
    if len(sys.argv) > 1 and sys.argv[1] == 'index-only':
        result = index_documents_from_directory()
        sys.exit(0 if result['failed'] == 0 else 1)
    
    elif len(sys.argv) > 1 and sys.argv[1] == 'startup':
        try:
            if os.getenv('SKIP_INDEXING') != 'true':
                index_documents_from_directory()
        except Exception as e:
            logger.error(f"Indexing failed: {e}")
            logger.info("Continuing to start server anyway...")
        
        logger.info("\n" + "="*60)
        logger.info("🚀 Starting API server on port 5000")
        logger.info("="*60 + "\n")
        
        cmd = [
            "gunicorn",
            "--workers", "1",
            "--threads", "2",
            "--bind", "0.0.0.0:9008",
            "--timeout", "120",
            "--access-logfile", "/app/logs/access.log",
            "--error-logfile", "/app/logs/error.log",
            "--log-level", "info",
            "--max-requests", "1000",
            "--max-requests-jitter", "100",
            "rag_system:app"
        ]
        
        subprocess.run(cmd, check=True)
        
    else:
        app.run(host='0.0.0.0', port=9008, debug=True)