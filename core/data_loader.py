"""Data loading utilities for graphs and communities."""

import logging
from pathlib import Path
from typing import List, Set, Union

import networkx as nx
from pydantic import BaseModel, validator

logger = logging.getLogger(__name__)


class LoadingConfig(BaseModel):
    """Configuration for data loading."""
    
    skip_comments: bool = True
    comment_prefix: str = "#"
    min_community_size: int = 1
    
    @validator('min_community_size')
    def validate_min_size(cls, v: int) -> int:
        """Validate minimum community size."""
        if v < 1:
            raise ValueError("Minimum community size must be at least 1")
        return v


class DataLoader:
    """Unified data loader for graphs and communities."""
    
    def __init__(self, config: LoadingConfig = None):
        """Initialize data loader with configuration.
        
        Args:
            config: Loading configuration options
        """
        self.config = config or LoadingConfig()
    
    def load_graph(self, edge_path: Union[str, Path]) -> nx.Graph:
        """Load graph from edge list file.
        
        Args:
            edge_path: Path to edge list file
            
        Returns:
            NetworkX Graph object
            
        Raises:
            FileNotFoundError: If edge file doesn't exist
            ValueError: If edge file format is invalid
        """
        edge_path = Path(edge_path)
        if not edge_path.exists():
            raise FileNotFoundError(f"Edge file not found: {edge_path}")
        
        logger.info(f"Loading graph from {edge_path}")
        graph = nx.Graph()
        
        try:
            with open(edge_path, 'r', encoding='utf-8') as file:
                for line_num, line in enumerate(file, 1):
                    line = line.strip()
                    
                    if not line or (self.config.skip_comments and 
                                  line.startswith(self.config.comment_prefix)):
                        continue
                    
                    try:
                        parts = line.split()
                        if len(parts) < 2:
                            logger.warning(f"Skipping invalid line {line_num}: {line}")
                            continue
                            
                        u, v = int(parts[0]), int(parts[1])
                        graph.add_edge(u, v)
                        
                    except ValueError as e:
                        logger.warning(f"Error parsing line {line_num}: {e}")
                        continue
                        
        except Exception as e:
            raise ValueError(f"Error reading edge file: {e}")
        
        logger.info(f"Graph loaded: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
        return graph
    
    def load_communities(self, community_path: Union[str, Path]) -> List[Set[int]]:
        """Load communities from file.
        
        Args:
            community_path: Path to community file
            
        Returns:
            List of communities (each community is a set of node IDs)
            
        Raises:
            FileNotFoundError: If community file doesn't exist
            ValueError: If community file format is invalid
        """
        community_path = Path(community_path)
        if not community_path.exists():
            raise FileNotFoundError(f"Community file not found: {community_path}")
        
        logger.info(f"Loading communities from {community_path}")
        communities = []
        
        try:
            with open(community_path, 'r', encoding='utf-8') as file:
                for line_num, line in enumerate(file, 1):
                    line = line.strip()
                    
                    if not line:
                        continue
                    
                    try:
                        nodes = [int(x) for x in line.split()]
                        if len(nodes) >= self.config.min_community_size:
                            communities.append(set(nodes))
                        else:
                            logger.debug(f"Skipping small community on line {line_num}: {len(nodes)} nodes")
                            
                    except ValueError as e:
                        logger.warning(f"Error parsing community on line {line_num}: {e}")
                        continue
                        
        except Exception as e:
            raise ValueError(f"Error reading community file: {e}")
        
        logger.info(f"Loaded {len(communities)} communities")
        return communities
    
    def load_filtered_communities(self, 
                                community_path: Union[str, Path], 
                                min_size: int) -> List[Set[int]]:
        """Load communities with size filtering.
        
        Args:
            community_path: Path to community file
            min_size: Minimum community size
            
        Returns:
            List of filtered communities
        """
        original_min_size = self.config.min_community_size
        self.config.min_community_size = min_size
        
        try:
            communities = self.load_communities(community_path)
        finally:
            self.config.min_community_size = original_min_size
            
        return communities
    
    @property
    def min_community_size(self) -> int:
        """Get minimum community size."""
        return self.config.min_community_size
    
    @min_community_size.setter
    def min_community_size(self, value: int) -> None:
        """Set minimum community size."""
        if value < 1:
            raise ValueError("Minimum community size must be at least 1")
        self.config.min_community_size = value