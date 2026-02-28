"""Parallel processing utilities for community analysis."""

import logging
from multiprocessing import Pool, cpu_count
from typing import List, Set, Callable, Any

import networkx as nx
from tqdm import tqdm

logger = logging.getLogger(__name__)


def _process_single_community_wrapper(args: tuple) -> Any:
    """Wrapper function for multiprocessing community analysis.
    
    Args:
        args: Tuple of (community_id, community, graph, analyzer_func)
        
    Returns:
        Result of analyzer function
    """
    community_id, community, graph, analyzer_func = args
    return analyzer_func(community_id, community)


class ParallelProcessor:
    """Parallel processor for community analysis tasks."""
    
    def __init__(self, n_processes: int = None):
        """Initialize parallel processor.
        
        Args:
            n_processes: Number of processes to use (if None, use CPU count)
        """
        self.n_processes = n_processes or cpu_count()
        logger.info(f"Initialized parallel processor with {self.n_processes} processes")
    
    def process_communities(self, 
                          graph: nx.Graph,
                          communities: List[Set[int]],
                          analyzer_func: Callable) -> List[Any]:
        """Process communities in parallel.
        
        Args:
            graph: NetworkX graph
            communities: List of communities to process
            analyzer_func: Function to analyze each community
            
        Returns:
            List of analysis results
        """
        if self.n_processes == 1:
            return self._process_sequential(communities, analyzer_func)
        
        return self._process_parallel(graph, communities, analyzer_func)
    
    def _process_sequential(self, 
                          communities: List[Set[int]],
                          analyzer_func: Callable) -> List[Any]:
        """Process communities sequentially.
        
        Args:
            communities: List of communities to process
            analyzer_func: Function to analyze each community
            
        Returns:
            List of analysis results
        """
        logger.info("Processing communities sequentially...")
        
        results = []
        for i, community in enumerate(tqdm(communities, desc="Processing communities")):
            try:
                result = analyzer_func(i, community)
                results.append(result)
            except Exception as e:
                logger.error(f"Error processing community {i}: {e}")
                continue
        
        return results
    
    def _process_parallel(self, 
                        graph: nx.Graph,
                        communities: List[Set[int]],
                        analyzer_func: Callable) -> List[Any]:
        """Process communities in parallel.
        
        Args:
            graph: NetworkX graph
            communities: List of communities to process
            analyzer_func: Function to analyze each community
            
        Returns:
            List of analysis results
        """
        logger.info(f"Processing communities with {self.n_processes} processes...")
        
        # Prepare arguments for multiprocessing
        args_list = [(i, community, graph, analyzer_func) 
                    for i, community in enumerate(communities)]
        
        results = []
        try:
            with Pool(processes=self.n_processes) as pool:
                # Use imap for progress tracking
                for result in tqdm(
                    pool.imap(_process_single_community_wrapper, args_list),
                    total=len(args_list),
                    desc="Processing communities"
                ):
                    if result is not None:
                        results.append(result)
                    
        except Exception as e:
            logger.error(f"Error in parallel processing: {e}")
            # Fallback to sequential processing
            logger.info("Falling back to sequential processing...")
            return self._process_sequential(communities, analyzer_func)
        
        return results
    
    def process_batch(self, 
                     items: List[Any],
                     process_func: Callable,
                     batch_size: int = 100) -> List[Any]:
        """Process items in batches for memory efficiency.
        
        Args:
            items: List of items to process
            process_func: Function to process each item
            batch_size: Size of each batch
            
        Returns:
            List of processing results
        """
        logger.info(f"Processing {len(items)} items in batches of {batch_size}")
        
        results = []
        for i in range(0, len(items), batch_size):
            batch = items[i:i + batch_size]
            
            if self.n_processes == 1:
                batch_results = [process_func(item) for item in batch]
            else:
                with Pool(processes=self.n_processes) as pool:
                    batch_results = pool.map(process_func, batch)
            
            results.extend(batch_results)
            logger.debug(f"Processed batch {i//batch_size + 1}")
        
        return results
    
    @staticmethod
    def chunk_list(items: List[Any], n_chunks: int) -> List[List[Any]]:
        """Split list into approximately equal chunks.
        
        Args:
            items: List to split
            n_chunks: Number of chunks
            
        Returns:
            List of chunks
        """
        chunk_size = len(items) // n_chunks
        remainder = len(items) % n_chunks
        
        chunks = []
        start = 0
        
        for i in range(n_chunks):
            current_chunk_size = chunk_size + (1 if i < remainder else 0)
            chunks.append(items[start:start + current_chunk_size])
            start += current_chunk_size
        
        return [chunk for chunk in chunks if chunk]  # Remove empty chunks
    
    @property
    def process_count(self) -> int:
        """Get number of processes."""
        return self.n_processes
    
    @process_count.setter
    def process_count(self, value: int) -> None:
        """Set number of processes."""
        if value < 1:
            raise ValueError("Number of processes must be at least 1")
        
        max_processes = cpu_count()
        if value > max_processes:
            logger.warning(f"Requested {value} processes, but only {max_processes} available")
            value = max_processes
        
        self.n_processes = value
        logger.info(f"Set process count to {self.n_processes}")