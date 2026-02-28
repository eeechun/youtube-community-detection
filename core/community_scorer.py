"""Core community scoring engine."""

import logging
from typing import Set

import networkx as nx
import numpy as np

from .graph_utils import GraphUtils

logger = logging.getLogger(__name__)


class CommunityScorer:
    """Core engine for calculating community quality metrics."""
    
    def __init__(self, graph: nx.Graph):
        """Initialize scorer with a graph.
        
        Args:
            graph: NetworkX graph for analysis
        """
        self.graph = graph
        self._node_count = graph.number_of_nodes()
        self._edge_count = graph.number_of_edges()
        self._median_degree = self._calculate_median_degree()
    
    def _calculate_median_degree(self) -> float:
        """Calculate median degree of the graph.
        
        Returns:
            Median degree value
        """
        if self._node_count == 0:
            return 0.0
        
        degrees = [self.graph.degree(node) for node in self.graph.nodes()]
        return float(np.median(degrees))
    
    def get_basic_stats(self, community: Set[int]) -> tuple:
        """Get basic community statistics.
        
        Args:
            community: Set of node IDs in the community
            
        Returns:
            Tuple of (size, internal_edges, boundary_edges)
        """
        return GraphUtils.get_community_stats(self.graph, community)
    
    def calculate_conductance(self, community: Set[int]) -> float:
        """Calculate conductance of a community.
        
        Args:
            community: Set of node IDs
            
        Returns:
            Conductance value
        """
        size, internal_edges, boundary_edges = self.get_basic_stats(community)
        denominator = 2 * internal_edges + boundary_edges
        
        return boundary_edges / denominator if denominator > 0 else 0.0
    
    def calculate_internal_density(self, community: Set[int]) -> float:
        """Calculate internal density of a community.
        
        Args:
            community: Set of node IDs
            
        Returns:
            Internal density value
        """
        size, internal_edges, _ = self.get_basic_stats(community)
        
        if size <= 1:
            return 0.0
        
        possible_edges = size * (size - 1) / 2
        return internal_edges / possible_edges if possible_edges > 0 else 0.0
    
    def calculate_expansion(self, community: Set[int]) -> float:
        """Calculate expansion of a community.
        
        Args:
            community: Set of node IDs
            
        Returns:
            Expansion value
        """
        size, _, boundary_edges = self.get_basic_stats(community)
        return boundary_edges / size if size > 0 else 0.0
    
    def calculate_cut_ratio(self, community: Set[int]) -> float:
        """Calculate cut ratio of a community.
        
        Args:
            community: Set of node IDs
            
        Returns:
            Cut ratio value
        """
        size, _, boundary_edges = self.get_basic_stats(community)
        
        if size == 0 or size == self._node_count:
            return 0.0
        
        denominator = size * (self._node_count - size)
        return boundary_edges / denominator if denominator > 0 else 0.0
    
    def calculate_normalized_cut(self, community: Set[int]) -> float:
        """Calculate normalized cut of a community.
        
        Args:
            community: Set of node IDs
            
        Returns:
            Normalized cut value
        """
        size, internal_edges, boundary_edges = self.get_basic_stats(community)
        
        term1 = boundary_edges / (2 * internal_edges + boundary_edges) if (2 * internal_edges + boundary_edges) > 0 else 0
        term2 = boundary_edges / (2 * (self._edge_count - internal_edges) + boundary_edges) if (2 * (self._edge_count - internal_edges) + boundary_edges) > 0 else 0
        
        return term1 + term2
    
    def calculate_max_odf(self, community: Set[int]) -> float:
        """Calculate maximum out-degree fraction.
        
        Args:
            community: Set of node IDs
            
        Returns:
            Maximum ODF value
        """
        max_odf = 0.0
        
        for node in community:
            if node not in self.graph:
                continue
                
            degree = self.graph.degree(node)
            if degree == 0:
                continue
            
            external_edges = sum(1 for neighbor in self.graph.neighbors(node) if neighbor not in community)
            odf = external_edges / degree
            max_odf = max(max_odf, odf)
        
        return max_odf
    
    def calculate_average_odf(self, community: Set[int]) -> float:
        """Calculate average out-degree fraction.
        
        Args:
            community: Set of node IDs
            
        Returns:
            Average ODF value
        """
        if not community:
            return 0.0
        
        total_odf = 0.0
        valid_nodes = 0
        
        for node in community:
            if node not in self.graph:
                continue
                
            degree = self.graph.degree(node)
            if degree == 0:
                continue
            
            external_edges = sum(1 for neighbor in self.graph.neighbors(node) if neighbor not in community)
            total_odf += external_edges / degree
            valid_nodes += 1
        
        return total_odf / valid_nodes if valid_nodes > 0 else 0.0
    
    def calculate_flake_odf(self, community: Set[int]) -> float:
        """Calculate flake out-degree fraction.
        
        Args:
            community: Set of node IDs
            
        Returns:
            Flake ODF value
        """
        if not community:
            return 0.0
        
        flake_nodes = 0
        valid_nodes = 0
        
        for node in community:
            if node not in self.graph:
                continue
                
            valid_nodes += 1
            degree = self.graph.degree(node)
            internal_edges = sum(1 for neighbor in self.graph.neighbors(node) if neighbor in community)
            
            if internal_edges < degree / 2:
                flake_nodes += 1
        
        return flake_nodes / valid_nodes if valid_nodes > 0 else 0.0
    
    def calculate_modularity(self, community: Set[int]) -> float:
        """Calculate modularity of a community.
        
        Args:
            community: Set of node IDs
            
        Returns:
            Modularity value
        """
        if self._edge_count == 0:
            return 0.0
        
        size, internal_edges, _ = self.get_basic_stats(community)
        
        degree_sum = sum(self.graph.degree(node) for node in community if node in self.graph)
        expected_edges = (degree_sum ** 2) / (4 * self._edge_count)
        
        return (internal_edges - expected_edges) / (4 * self._edge_count)
    
    @property
    def node_count(self) -> int:
        """Get total number of nodes in graph."""
        return self._node_count
    
    @property
    def edge_count(self) -> int:
        """Get total number of edges in graph."""
        return self._edge_count
    
    @property
    def median_degree(self) -> float:
        """Get median degree of the graph."""
        return self._median_degree