"""Quality metrics for community analysis."""

import logging
from dataclasses import dataclass
from typing import Set

import networkx as nx
import numpy as np

from core.community_scorer import CommunityScorer

logger = logging.getLogger(__name__)


@dataclass
class QualityResult:
    """Result of quality analysis."""
    
    modularity: float
    max_odf: float
    average_odf: float
    flake_odf: float
    triangle_participation_ratio: float
    fraction_over_median_degree: float


class QualityMetrics:
    """Calculator for quality-based community metrics."""
    
    def __init__(self, graph: nx.Graph):
        """Initialize with a graph.
        
        Args:
            graph: NetworkX graph for analysis
        """
        self.graph = graph
        self.scorer = CommunityScorer(graph)
    
    def calculate_modularity(self, community: Set[int]) -> float:
        """Calculate modularity of a community.
        
        Modularity measures the strength of division of a network into communities.
        
        Args:
            community: Set of node IDs in the community
            
        Returns:
            Modularity value
        """
        return self.scorer.calculate_modularity(community)
    
    def calculate_max_odf(self, community: Set[int]) -> float:
        """Calculate maximum out-degree fraction.
        
        Maximum ODF is the highest fraction of external connections
        among all nodes in the community.
        
        Args:
            community: Set of node IDs in the community
            
        Returns:
            Maximum ODF value (0.0 to 1.0)
        """
        return self.scorer.calculate_max_odf(community)
    
    def calculate_average_odf(self, community: Set[int]) -> float:
        """Calculate average out-degree fraction.
        
        Average ODF is the mean fraction of external connections
        across all nodes in the community.
        
        Args:
            community: Set of node IDs in the community
            
        Returns:
            Average ODF value (0.0 to 1.0)
        """
        return self.scorer.calculate_average_odf(community)
    
    def calculate_flake_odf(self, community: Set[int]) -> float:
        """Calculate flake out-degree fraction.
        
        Flake ODF is the fraction of nodes that have more external
        than internal connections.
        
        Args:
            community: Set of node IDs in the community
            
        Returns:
            Flake ODF value (0.0 to 1.0)
        """
        return self.scorer.calculate_flake_odf(community)
    
    def calculate_triangle_participation_ratio(self, community: Set[int]) -> float:
        """Calculate triangle participation ratio.
        
        TPR is the fraction of nodes that participate in at least
        one triangle within the community.
        
        Args:
            community: Set of node IDs in the community
            
        Returns:
            Triangle participation ratio (0.0 to 1.0)
        """
        if not community:
            return 0.0
        
        triangle_nodes = 0
        valid_nodes = 0
        
        for node in community:
            if node not in self.graph:
                continue
                
            valid_nodes += 1
            neighbors_in_community = [neighbor for neighbor in self.graph.neighbors(node) 
                                    if neighbor in community]
            
            has_triangle = False
            for i, neighbor1 in enumerate(neighbors_in_community):
                for neighbor2 in neighbors_in_community[i+1:]:
                    if self.graph.has_edge(neighbor1, neighbor2):
                        has_triangle = True
                        break
                if has_triangle:
                    break
            
            if has_triangle:
                triangle_nodes += 1
        
        return triangle_nodes / valid_nodes if valid_nodes > 0 else 0.0
    
    def calculate_fraction_over_median_degree(self, community: Set[int]) -> float:
        """Calculate fraction of nodes with internal degree over median.
        
        FOMD is the fraction of nodes in the community whose internal degree
        exceeds the median degree of the entire graph.
        
        Args:
            community: Set of node IDs in the community
            
        Returns:
            FOMD value (0.0 to 1.0)
        """
        if not community:
            return 0.0
        
        median_degree = self.scorer.median_degree
        count = 0
        valid_nodes = 0
        
        for node in community:
            if node not in self.graph:
                continue
                
            valid_nodes += 1
            internal_degree = sum(1 for neighbor in self.graph.neighbors(node) 
                                if neighbor in community)
            
            if internal_degree > median_degree:
                count += 1
        
        return count / valid_nodes if valid_nodes > 0 else 0.0
    
    def calculate_clustering_coefficient(self, community: Set[int]) -> float:
        """Calculate average clustering coefficient within community.
        
        Args:
            community: Set of node IDs in the community
            
        Returns:
            Average clustering coefficient
        """
        if not community:
            return 0.0
        
        subgraph = self.graph.subgraph(community)
        clustering = nx.clustering(subgraph)
        
        return np.mean(list(clustering.values())) if clustering else 0.0
    
    def calculate_separability(self, community: Set[int]) -> float:
        """Calculate separability of a community.
        
        Separability measures how well-separated a community is
        from the rest of the graph.
        
        Args:
            community: Set of node IDs in the community
            
        Returns:
            Separability value
        """
        if not community:
            return 0.0
        
        internal_edges = 0
        external_edges = 0
        
        for node in community:
            if node not in self.graph:
                continue
                
            for neighbor in self.graph.neighbors(node):
                if neighbor in community and node < neighbor:
                    internal_edges += 1
                elif neighbor not in community:
                    external_edges += 1
        
        total_edges = internal_edges + external_edges
        return internal_edges / total_edges if total_edges > 0 else 0.0
    
    def calculate_all_quality(self, community: Set[int]) -> QualityResult:
        """Calculate all quality metrics for a community.
        
        Args:
            community: Set of node IDs in the community
            
        Returns:
            QualityResult with all quality metrics
        """
        return QualityResult(
            modularity=self.calculate_modularity(community),
            max_odf=self.calculate_max_odf(community),
            average_odf=self.calculate_average_odf(community),
            flake_odf=self.calculate_flake_odf(community),
            triangle_participation_ratio=self.calculate_triangle_participation_ratio(community),
            fraction_over_median_degree=self.calculate_fraction_over_median_degree(community)
        )