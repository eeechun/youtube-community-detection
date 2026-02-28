"""Connectivity metrics for community analysis."""

import logging
from dataclasses import dataclass
from typing import Set

import networkx as nx

from core.community_scorer import CommunityScorer

logger = logging.getLogger(__name__)


@dataclass
class ConnectivityResult:
    """Result of connectivity analysis."""
    
    conductance: float
    expansion: float
    cut_ratio: float
    normalized_cut: float


class ConnectivityMetrics:
    """Calculator for connectivity-based community metrics."""
    
    def __init__(self, graph: nx.Graph):
        """Initialize with a graph.
        
        Args:
            graph: NetworkX graph for analysis
        """
        self.graph = graph
        self.scorer = CommunityScorer(graph)
    
    def calculate_conductance(self, community: Set[int]) -> float:
        """Calculate conductance of a community.
        
        Conductance measures the fraction of edges leaving the community
        relative to the total number of edges incident to the community.
        
        Args:
            community: Set of node IDs in the community
            
        Returns:
            Conductance value (0.0 to 1.0)
        """
        return self.scorer.calculate_conductance(community)
    
    def calculate_expansion(self, community: Set[int]) -> float:
        """Calculate expansion of a community.
        
        Expansion is the number of edges leaving the community
        divided by the number of nodes in the community.
        
        Args:
            community: Set of node IDs in the community
            
        Returns:
            Expansion value
        """
        return self.scorer.calculate_expansion(community)
    
    def calculate_cut_ratio(self, community: Set[int]) -> float:
        """Calculate cut ratio of a community.
        
        Cut ratio is the fraction of edges between the community
        and the rest of the graph over all possible edges.
        
        Args:
            community: Set of node IDs in the community
            
        Returns:
            Cut ratio value
        """
        return self.scorer.calculate_cut_ratio(community)
    
    def calculate_normalized_cut(self, community: Set[int]) -> float:
        """Calculate normalized cut of a community.
        
        Normalized cut balances the cut size with the volumes
        of the partitions.
        
        Args:
            community: Set of node IDs in the community
            
        Returns:
            Normalized cut value
        """
        return self.scorer.calculate_normalized_cut(community)
    
    def calculate_all_connectivity(self, community: Set[int]) -> ConnectivityResult:
        """Calculate all connectivity metrics for a community.
        
        Args:
            community: Set of node IDs in the community
            
        Returns:
            ConnectivityResult with all connectivity metrics
        """
        return ConnectivityResult(
            conductance=self.calculate_conductance(community),
            expansion=self.calculate_expansion(community),
            cut_ratio=self.calculate_cut_ratio(community),
            normalized_cut=self.calculate_normalized_cut(community)
        )
    
    def calculate_volume(self, community: Set[int]) -> int:
        """Calculate volume (total degree) of a community.
        
        Args:
            community: Set of node IDs in the community
            
        Returns:
            Total degree of all nodes in the community
        """
        return sum(self.graph.degree(node) for node in community if node in self.graph)
    
    def calculate_boundary_volume(self, community: Set[int]) -> int:
        """Calculate boundary volume of a community.
        
        Args:
            community: Set of node IDs in the community
            
        Returns:
            Number of edges crossing the community boundary
        """
        boundary_edges = 0
        
        for node in community:
            if node not in self.graph:
                continue
                
            for neighbor in self.graph.neighbors(node):
                if neighbor not in community:
                    boundary_edges += 1
        
        return boundary_edges