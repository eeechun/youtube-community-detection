"""Main community analyzer with unified interface."""

import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Set, Union, Optional

import pandas as pd
import networkx as nx
from pydantic import BaseModel, validator

from core import DataLoader, GraphUtils
from metrics import BasicMetrics, ConnectivityMetrics, QualityMetrics, OverlapMetrics
from utils.parallel_utils import ParallelProcessor

logger = logging.getLogger(__name__)


class AnalysisConfig(BaseModel):
    """Configuration for community analysis."""
    
    use_parallel: bool = True
    n_processes: int = 4
    min_community_size: int = 2
    output_format: str = "csv"
    save_results: bool = True
    
    @validator('n_processes')
    def validate_processes(cls, v: int) -> int:
        """Validate number of processes."""
        if v < 1:
            raise ValueError("Number of processes must be at least 1")
        return v
    
    @validator('output_format')
    def validate_format(cls, v: str) -> str:
        """Validate output format."""
        if v not in ["csv", "json", "pickle"]:
            raise ValueError("Output format must be csv, json, or pickle")
        return v


@dataclass
class CommunityAnalysisResult:
    """Result of community analysis."""
    
    community_id: int
    size: int
    internal_edges: int
    boundary_edges: int
    density: float
    conductance: float
    expansion: float
    cut_ratio: float
    normalized_cut: float
    modularity: float
    max_odf: float
    average_odf: float
    flake_odf: float
    triangle_participation_ratio: float
    fraction_over_median_degree: float


@dataclass
class OverallAnalysisResult:
    """Overall analysis results."""
    
    graph_nodes: int
    graph_edges: int
    total_communities: int
    average_community_size: float
    largest_community: int
    smallest_community: int
    coverage: float
    coverage_on_subgraph: float
    overlapping_modularity: Optional[float]
    node_overlap_stats: Dict


class CommunityAnalyzer:
    """Main analyzer for community detection results."""
    
    def __init__(self, 
                 edge_file: Union[str, Path], 
                 community_file: Union[str, Path],
                 config: AnalysisConfig = None):
        """Initialize analyzer with data files.
        
        Args:
            edge_file: Path to edge list file
            community_file: Path to community file
            config: Analysis configuration
        """
        self.edge_file = Path(edge_file)
        self.community_file = Path(community_file)
        self.config = config or AnalysisConfig()
        
        self.data_loader = DataLoader()
        self.graph: Optional[nx.Graph] = None
        self.communities: Optional[List[Set[int]]] = None
        
        self._basic_metrics: Optional[BasicMetrics] = None
        self._connectivity_metrics: Optional[ConnectivityMetrics] = None
        self._quality_metrics: Optional[QualityMetrics] = None
        self._overlap_metrics: Optional[OverlapMetrics] = None
    
    def load_data(self) -> None:
        """Load graph and community data."""
        logger.info("Loading data...")
        
        self.graph = self.data_loader.load_graph(self.edge_file)
        all_communities = self.data_loader.load_communities(self.community_file)
        
        self.communities = GraphUtils.validate_communities(self.graph, all_communities)
        self.communities = [community for community in self.communities 
                          if len(community) >= self.config.min_community_size]
        
        logger.info(f"Loaded {len(self.communities)} valid communities")
        
        self._initialize_metrics()
    
    def _initialize_metrics(self) -> None:
        """Initialize metric calculators."""
        self._basic_metrics = BasicMetrics(self.graph)
        self._connectivity_metrics = ConnectivityMetrics(self.graph)
        self._quality_metrics = QualityMetrics(self.graph)
        self._overlap_metrics = OverlapMetrics(self.graph)
    
    def analyze_single_community(self, community_id: int, community: Set[int]) -> CommunityAnalysisResult:
        """Analyze a single community.
        
        Args:
            community_id: ID of the community
            community: Set of node IDs in the community
            
        Returns:
            CommunityAnalysisResult with all metrics
        """
        basic_stats = self._basic_metrics.calculate_community_stats(community)
        connectivity_result = self._connectivity_metrics.calculate_all_connectivity(community)
        quality_result = self._quality_metrics.calculate_all_quality(community)
        
        return CommunityAnalysisResult(
            community_id=community_id,
            size=basic_stats.size,
            internal_edges=basic_stats.internal_edges,
            boundary_edges=basic_stats.boundary_edges,
            density=basic_stats.density,
            conductance=connectivity_result.conductance,
            expansion=connectivity_result.expansion,
            cut_ratio=connectivity_result.cut_ratio,
            normalized_cut=connectivity_result.normalized_cut,
            modularity=quality_result.modularity,
            max_odf=quality_result.max_odf,
            average_odf=quality_result.average_odf,
            flake_odf=quality_result.flake_odf,
            triangle_participation_ratio=quality_result.triangle_participation_ratio,
            fraction_over_median_degree=quality_result.fraction_over_median_degree
        )
    
    def analyze_all_communities(self) -> List[CommunityAnalysisResult]:
        """Analyze all communities.
        
        Returns:
            List of analysis results for all communities
        """
        if self.graph is None or self.communities is None:
            self.load_data()
        
        logger.info(f"Analyzing {len(self.communities)} communities...")
        
        if self.config.use_parallel and self.config.n_processes > 1:
            processor = ParallelProcessor(self.config.n_processes)
            return processor.process_communities(
                self.graph, self.communities, self.analyze_single_community
            )
        else:
            results = []
            for i, community in enumerate(self.communities):
                result = self.analyze_single_community(i, community)
                results.append(result)
            return results
    
    def analyze_overall(self) -> OverallAnalysisResult:
        """Analyze overall community structure.
        
        Returns:
            OverallAnalysisResult with overall metrics
        """
        if self.graph is None or self.communities is None:
            self.load_data()
        
        logger.info("Calculating overall metrics...")
        
        basic_stats = self._basic_metrics.calculate_overall_stats(self.communities)
        coverage_result = self._overlap_metrics.calculate_coverage(self.communities)
        overlap_result = self._overlap_metrics.calculate_node_overlap(self.communities)
        
        overlapping_modularity = self._overlap_metrics.calculate_overlapping_modularity(
            self.communities
        )
        
        return OverallAnalysisResult(
            graph_nodes=self.graph.number_of_nodes(),
            graph_edges=self.graph.number_of_edges(),
            total_communities=basic_stats.total_communities,
            average_community_size=basic_stats.average_size,
            largest_community=basic_stats.largest_size,
            smallest_community=basic_stats.smallest_size,
            coverage=coverage_result.coverage,
            coverage_on_subgraph=coverage_result.coverage_on_subgraph,
            overlapping_modularity=overlapping_modularity,
            node_overlap_stats=asdict(overlap_result)
        )
    
    def analyze(self, metrics: Optional[List[str]] = None) -> Dict:
        """Run complete analysis.
        
        Args:
            metrics: List of specific metrics to calculate (if None, calculate all)
            
        Returns:
            Dictionary with analysis results
        """
        community_results = self.analyze_all_communities()
        overall_result = self.analyze_overall()
        
        results = {
            'overall': asdict(overall_result),
            'communities': [asdict(result) for result in community_results],
            'config': self.config.dict()
        }
        
        if self.config.save_results:
            self.save_results(results)
        
        return results
    
    def save_results(self, results: Dict, output_path: Optional[Path] = None) -> None:
        """Save analysis results to file.
        
        Args:
            results: Analysis results dictionary
            output_path: Output file path (if None, generate automatically)
        """
        if output_path is None:
            output_path = Path(f"community_analysis_results.{self.config.output_format}")
        
        if self.config.output_format == "csv":
            df = pd.DataFrame(results['communities'])
            df.to_csv(output_path, index=False, float_format='%.6f')
        elif self.config.output_format == "json":
            import json
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=2, default=str)
        elif self.config.output_format == "pickle":
            import pickle
            with open(output_path, 'wb') as f:
                pickle.dump(results, f)
        
        logger.info(f"Results saved to {output_path}")
    
    def get_top_communities(self, metric: str = "size", top_k: int = 10) -> List[CommunityAnalysisResult]:
        """Get top K communities by specified metric.
        
        Args:
            metric: Metric to sort by
            top_k: Number of top communities to return
            
        Returns:
            List of top communities
        """
        results = self.analyze_all_communities()
        
        try:
            sorted_results = sorted(results, key=lambda x: getattr(x, metric), reverse=True)
            return sorted_results[:top_k]
        except AttributeError:
            logger.error(f"Invalid metric: {metric}")
            return results[:top_k]
    
    @property
    def graph_info(self) -> Dict:
        """Get basic graph information."""
        if self.graph is None:
            self.load_data()
        
        return {
            'nodes': self.graph.number_of_nodes(),
            'edges': self.graph.number_of_edges(),
            'communities': len(self.communities) if self.communities else 0
        }