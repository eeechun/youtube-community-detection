"""Basic metrics for community analysis."""

import logging
from dataclasses import dataclass
from typing import Dict, List, Set

import networkx as nx

from core.graph_utils import GraphUtils

logger = logging.getLogger(__name__)


@dataclass
class CommunityStats:
    """Basic statistics for a community."""
    
    size: int
    internal_edges: int
    boundary_edges: int
    density: float
    average_degree: float


@dataclass
class OverallStats:
    """Overall statistics for all communities."""
    
    total_communities: int
    average_size: float
    largest_size: int
    smallest_size: int
    total_nodes: int
    coverage_rate: float


class BasicMetrics:
    """Calculator for basic community metrics."""
    
    def __init__(self, graph: nx.Graph):
        """Initialize with a graph.
        
        Args:
            graph: NetworkX graph for analysis
        """
        self.graph = graph
    
    def calculate_community_stats(self, community: Set[int]) -> CommunityStats:
        """Calculate basic statistics for a single community.
        
        Args:
            community: Set of node IDs in the community
            
        Returns:
            CommunityStats object with basic metrics
        """
        size, internal_edges, boundary_edges = GraphUtils.get_community_stats(self.graph, community)
        
        density = self._calculate_density(size, internal_edges)
        average_degree = self._calculate_average_degree(size, internal_edges)
        
        return CommunityStats(
            size=size,
            internal_edges=internal_edges,
            boundary_edges=boundary_edges,
            density=density,
            average_degree=average_degree
        )
    
    def calculate_overall_stats(self, communities: List[Set[int]]) -> OverallStats:
        """Calculate overall statistics for all communities.
        
        Args:
            communities: List of communities
            
        Returns:
            OverallStats object with overall metrics
        """
        if not communities:
            return OverallStats(0, 0.0, 0, 0, 0, 0.0)
        
        sizes = [len(community) for community in communities]
        covered_nodes = GraphUtils.get_nodes_in_communities(communities)
        coverage_rate = len(covered_nodes) / self.graph.number_of_nodes() if self.graph.number_of_nodes() > 0 else 0.0
        
        return OverallStats(
            total_communities=len(communities),
            average_size=sum(sizes) / len(sizes),
            largest_size=max(sizes),
            smallest_size=min(sizes),
            total_nodes=len(covered_nodes),
            coverage_rate=coverage_rate
        )
    
    def calculate_size_distribution(self, communities: List[Set[int]]) -> Dict[int, int]:
        """Calculate community size distribution.
        
        Args:
            communities: List of communities
            
        Returns:
            Dictionary mapping size to count
        """
        from collections import Counter
        
        sizes = [len(community) for community in communities]
        return dict(Counter(sizes))
    
    def calculate_top_densities(self, communities: List[Set[int]], top_k: int = 10) -> List[tuple]:
        """Calculate densities for top K largest communities.
        
        Args:
            communities: List of communities
            top_k: Number of top communities to analyze
            
        Returns:
            List of (community_index, size, density) tuples
        """
        sorted_communities = sorted(enumerate(communities), key=lambda x: len(x[1]), reverse=True)
        top_communities = sorted_communities[:top_k]
        
        results = []
        for idx, community in top_communities:
            stats = self.calculate_community_stats(community)
            results.append((idx, stats.size, stats.density))
        
        return results
    
    def _calculate_density(self, size: int, internal_edges: int) -> float:
        """Calculate internal density of a community.
        
        Args:
            size: Number of nodes in community
            internal_edges: Number of internal edges
            
        Returns:
            Density value (0.0 to 1.0)
        """
        if size <= 1:
            return 0.0
        
        possible_edges = size * (size - 1) / 2
        return internal_edges / possible_edges if possible_edges > 0 else 0.0
    
    def _calculate_average_degree(self, size: int, internal_edges: int) -> float:
        """Calculate average internal degree.
        
        Args:
            size: Number of nodes in community
            internal_edges: Number of internal edges
            
        Returns:
            Average degree value
        """
        return 2 * internal_edges / size if size > 0 else 0.0