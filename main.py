"""Main entry point for community analysis."""

import argparse
import logging
from pathlib import Path
from typing import List, Optional

import pandas as pd

from analysis import CommunityAnalyzer, CommunityVisualizer
from analysis.community_analyzer import AnalysisConfig


def setup_logging(level: str = "INFO") -> None:
    """Setup logging configuration.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR)
    """
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('community_analysis.log')
        ]
    )


def run_basic_analysis(edge_file: Path, 
                      community_file: Path,
                      output_dir: Path = Path("results"),
                      config: Optional[AnalysisConfig] = None) -> None:
    """Run basic community analysis.
    
    Args:
        edge_file: Path to edge list file
        community_file: Path to community file
        output_dir: Directory to save results
        config: Analysis configuration
    """
    logger = logging.getLogger(__name__)
    
    output_dir.mkdir(exist_ok=True)
    
    # Initialize analyzer
    analyzer = CommunityAnalyzer(edge_file, community_file, config)
    
    # Run analysis
    logger.info("Starting community analysis...")
    results = analyzer.analyze()
    
    # Save detailed results
    results_path = output_dir / "community_analysis_results.csv"
    analyzer.save_results(results, results_path)
    
    # Print summary
    overall = results['overall']
    logger.info("=== Analysis Summary ===")
    logger.info(f"Graph: {overall['graph_nodes']} nodes, {overall['graph_edges']} edges")
    logger.info(f"Communities: {overall['total_communities']}")
    logger.info(f"Average community size: {overall['average_community_size']:.2f}")
    logger.info(f"Coverage: {overall['coverage']:.4f}")
    logger.info(f"Coverage on subgraph: {overall['coverage_on_subgraph']:.4f}")
    
    if overall['overlapping_modularity'] is not None:
        logger.info(f"Overlapping modularity: {overall['overlapping_modularity']:.4f}")


def run_with_visualization(edge_file: Path,
                         community_file: Path,
                         output_dir: Path = Path("results"),
                         config: Optional[AnalysisConfig] = None) -> None:
    """Run analysis with visualization.
    
    Args:
        edge_file: Path to edge list file
        community_file: Path to community file
        output_dir: Directory to save results
        config: Analysis configuration
    """
    logger = logging.getLogger(__name__)
    
    output_dir.mkdir(exist_ok=True)
    
    # Run basic analysis
    analyzer = CommunityAnalyzer(edge_file, community_file, config)
    results = analyzer.analyze()
    
    # Create DataFrame for visualization
    df = pd.DataFrame(results['communities'])
    
    # Initialize visualizer
    visualizer = CommunityVisualizer()
    
    # Generate visualizations
    logger.info("Creating visualizations...")
    
    # Size distribution
    sizes = df['size'].tolist()
    visualizer.plot_size_distribution(
        sizes, 
        save_path=output_dir / "size_distribution.png"
    )
    
    # Node overlap
    overlap_stats = results['overall']['node_overlap_stats']
    visualizer.plot_node_overlap(
        overlap_stats['node_overlap_distribution'],
        save_path=output_dir / "node_overlap.png"
    )
    
    # Metric distributions
    key_metrics = ['conductance', 'modularity', 'density', 'max_odf']
    for metric in key_metrics:
        if metric in df.columns:
            visualizer.plot_metric_distribution(
                df, metric,
                save_path=output_dir / f"{metric}_distribution.png"
            )
    
    # Correlation matrix
    visualizer.plot_correlation_matrix(
        df,
        save_path=output_dir / "correlation_matrix.png"
    )
    
    # Dashboard
    visualizer.create_summary_dashboard(
        df, sizes, overlap_stats['node_overlap_distribution'],
        save_path=output_dir / "dashboard.png"
    )
    
    logger.info(f"Visualizations saved to {output_dir}")


def run_custom_analysis(edge_file: Path,
                       community_file: Path,
                       metrics: List[str],
                       output_dir: Path = Path("results")) -> None:
    """Run custom analysis with specific metrics.
    
    Args:
        edge_file: Path to edge list file
        community_file: Path to community file
        metrics: List of specific metrics to calculate
        output_dir: Directory to save results
    """
    logger = logging.getLogger(__name__)
    
    config = AnalysisConfig(save_results=True)
    analyzer = CommunityAnalyzer(edge_file, community_file, config)
    
    # Note: In this refactored version, all metrics are calculated
    # The 'metrics' parameter could be used for filtering results
    results = analyzer.analyze()
    
    # Filter results if specific metrics requested
    if metrics:
        df = pd.DataFrame(results['communities'])
        available_metrics = [m for m in metrics if m in df.columns]
        
        if available_metrics:
            filtered_df = df[['community_id'] + available_metrics]
            output_path = output_dir / "custom_analysis_results.csv"
            filtered_df.to_csv(output_path, index=False)
            logger.info(f"Custom analysis results saved to {output_path}")
        else:
            logger.warning("None of the requested metrics are available")


def main() -> None:
    """Main function with command line interface."""
    parser = argparse.ArgumentParser(description="Community Analysis Tool")
    
    parser.add_argument("edge_file", type=Path, help="Path to edge list file")
    parser.add_argument("community_file", type=Path, help="Path to community file")
    parser.add_argument("--output-dir", type=Path, default=Path("results"),
                       help="Output directory for results")
    parser.add_argument("--mode", choices=["basic", "visual", "custom"],
                       default="basic", help="Analysis mode")
    parser.add_argument("--metrics", nargs="+", 
                       help="Specific metrics for custom analysis")
    parser.add_argument("--processes", type=int, default=4,
                       help="Number of parallel processes")
    parser.add_argument("--min-size", type=int, default=2,
                       help="Minimum community size")
    parser.add_argument("--log-level", default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="Logging level")
    parser.add_argument("--no-parallel", action="store_true",
                       help="Disable parallel processing")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)
    
    # Validate input files
    if not args.edge_file.exists():
        logger.error(f"Edge file not found: {args.edge_file}")
        return
    
    if not args.community_file.exists():
        logger.error(f"Community file not found: {args.community_file}")
        return
    
    # Create configuration
    config = AnalysisConfig(
        use_parallel=not args.no_parallel,
        n_processes=args.processes,
        min_community_size=args.min_size,
        save_results=True
    )
    
    # Run analysis based on mode
    try:
        if args.mode == "basic":
            run_basic_analysis(args.edge_file, args.community_file, args.output_dir, config)
        elif args.mode == "visual":
            run_with_visualization(args.edge_file, args.community_file, args.output_dir, config)
        elif args.mode == "custom":
            if not args.metrics:
                logger.error("Custom mode requires --metrics argument")
                return
            run_custom_analysis(args.edge_file, args.community_file, args.metrics, args.output_dir)
        
        logger.info("Analysis completed successfully!")
        
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        raise


def example_usage() -> None:
    """Example usage of the community analysis library."""
    logger = logging.getLogger(__name__)
    
    # Example 1: Basic usage
    logger.info("=== Example 1: Basic Analysis ===")
    
    analyzer = CommunityAnalyzer("ungraph.txt", "top5000.txt")
    results = analyzer.analyze()
    
    logger.info(f"Analyzed {results['overall']['total_communities']} communities")
    
    # Example 2: Custom configuration
    logger.info("=== Example 2: Custom Configuration ===")
    
    config = AnalysisConfig(
        use_parallel=True,
        n_processes=8,
        min_community_size=5,
        output_format="json"
    )
    
    analyzer = CommunityAnalyzer("ungraph.txt", "top5000.txt", config)
    top_communities = analyzer.get_top_communities("modularity", 10)
    
    logger.info(f"Top 10 communities by modularity found")
    
    # Example 3: Visualization
    logger.info("=== Example 3: Visualization ===")
    
    import pandas as pd
    
    df = pd.DataFrame(results['communities'])
    visualizer = CommunityVisualizer()
    
    # Create various plots
    visualizer.plot_size_distribution(df['size'].tolist())
    visualizer.plot_correlation_matrix(df)


if __name__ == "__main__":
    main()