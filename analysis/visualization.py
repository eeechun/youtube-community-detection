"""Visualization utilities for community analysis."""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class CommunityVisualizer:
    """Visualizer for community analysis results."""
    
    def __init__(self, style: str = "whitegrid", figsize: Tuple[int, int] = (12, 8)):
        """Initialize visualizer.
        
        Args:
            style: Seaborn style for plots
            figsize: Default figure size
        """
        self.style = style
        self.figsize = figsize
        sns.set_style(style)
        plt.rcParams['figure.figsize'] = figsize
    
    def plot_size_distribution(self, 
                             community_sizes: List[int], 
                             bins: int = 50,
                             save_path: Optional[Path] = None) -> None:
        """Plot community size distribution.
        
        Args:
            community_sizes: List of community sizes
            bins: Number of histogram bins
            save_path: Path to save plot (if None, display only)
        """
        plt.figure(figsize=self.figsize)
        
        sns.histplot(community_sizes, bins=bins, kde=True)
        plt.title("Community Size Distribution")
        plt.xlabel("Community Size")
        plt.ylabel("Number of Communities")
        plt.grid(True, alpha=0.3)
        
        # Add statistics text
        stats_text = f"Total: {len(community_sizes)}\n"
        stats_text += f"Mean: {np.mean(community_sizes):.2f}\n"
        stats_text += f"Median: {np.median(community_sizes):.2f}\n"
        stats_text += f"Max: {max(community_sizes)}\n"
        stats_text += f"Min: {min(community_sizes)}"
        
        plt.text(0.7, 0.9, stats_text, transform=plt.gca().transAxes,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"),
                verticalalignment='top')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Node overlap plot saved to {save_path}")
        
        plt.show()
    
    def plot_metric_distribution(self, 
                               results_df: pd.DataFrame, 
                               metric: str,
                               bins: int = 30,
                               save_path: Optional[Path] = None) -> None:
        """Plot distribution of a specific metric.
        
        Args:
            results_df: DataFrame with community analysis results
            metric: Name of metric column to plot
            bins: Number of histogram bins
            save_path: Path to save plot (if None, display only)
        """
        if metric not in results_df.columns:
            logger.error(f"Metric '{metric}' not found in results")
            return
        
        plt.figure(figsize=self.figsize)
        
        values = results_df[metric].dropna()
        sns.histplot(values, bins=bins, kde=True)
        plt.title(f"{metric.replace('_', ' ').title()} Distribution")
        plt.xlabel(metric.replace('_', ' ').title())
        plt.ylabel("Number of Communities")
        plt.grid(True, alpha=0.3)
        
        # Add statistics
        stats_text = f"Mean: {values.mean():.4f}\n"
        stats_text += f"Median: {values.median():.4f}\n"
        stats_text += f"Std: {values.std():.4f}"
        
        plt.text(0.7, 0.9, stats_text, transform=plt.gca().transAxes,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"),
                verticalalignment='top')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Metric distribution plot saved to {save_path}")
        
        plt.show()
    
    def plot_correlation_matrix(self, 
                              results_df: pd.DataFrame,
                              metrics: Optional[List[str]] = None,
                              save_path: Optional[Path] = None) -> None:
        """Plot correlation matrix of metrics.
        
        Args:
            results_df: DataFrame with community analysis results
            metrics: List of metrics to include (if None, use all numeric columns)
            save_path: Path to save plot (if None, display only)
        """
        if metrics is None:
            numeric_cols = results_df.select_dtypes(include=[np.number]).columns
            metrics = [col for col in numeric_cols if col != 'community_id']
        
        correlation_matrix = results_df[metrics].corr()
        
        plt.figure(figsize=(10, 8))
        
        mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
        sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='coolwarm',
                   center=0, square=True, fmt='.2f', cbar_kws={"shrink": .8})
        
        plt.title("Metric Correlation Matrix")
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Correlation matrix saved to {save_path}")
        
        plt.show()
    
    def plot_scatter_comparison(self, 
                              results_df: pd.DataFrame,
                              x_metric: str,
                              y_metric: str,
                              size_metric: Optional[str] = None,
                              save_path: Optional[Path] = None) -> None:
        """Plot scatter comparison of two metrics.
        
        Args:
            results_df: DataFrame with community analysis results
            x_metric: Metric for x-axis
            y_metric: Metric for y-axis
            size_metric: Metric for point sizes (optional)
            save_path: Path to save plot (if None, display only)
        """
        plt.figure(figsize=self.figsize)
        
        if size_metric and size_metric in results_df.columns:
            sizes = results_df[size_metric] * 20  # Scale for visibility
            plt.scatter(results_df[x_metric], results_df[y_metric], 
                       s=sizes, alpha=0.6, c='steelblue')
        else:
            plt.scatter(results_df[x_metric], results_df[y_metric], 
                       alpha=0.6, c='steelblue')
        
        plt.xlabel(x_metric.replace('_', ' ').title())
        plt.ylabel(y_metric.replace('_', ' ').title())
        plt.title(f"{y_metric.replace('_', ' ').title()} vs {x_metric.replace('_', ' ').title()}")
        plt.grid(True, alpha=0.3)
        
        # Add correlation coefficient
        correlation = results_df[x_metric].corr(results_df[y_metric])
        plt.text(0.05, 0.95, f"Correlation: {correlation:.3f}", 
                transform=plt.gca().transAxes,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"),
                verticalalignment='top')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Scatter plot saved to {save_path}")
        
        plt.show()
    
    def plot_top_communities(self, 
                           results_df: pd.DataFrame,
                           metric: str = "size",
                           top_k: int = 10,
                           save_path: Optional[Path] = None) -> None:
        """Plot top K communities by specified metric.
        
        Args:
            results_df: DataFrame with community analysis results
            metric: Metric to rank by
            top_k: Number of top communities to show
            save_path: Path to save plot (if None, display only)
        """
        if metric not in results_df.columns:
            logger.error(f"Metric '{metric}' not found in results")
            return
        
        top_communities = results_df.nlargest(top_k, metric)
        
        plt.figure(figsize=self.figsize)
        
        bars = plt.bar(range(len(top_communities)), top_communities[metric])
        plt.title(f"Top {top_k} Communities by {metric.replace('_', ' ').title()}")
        plt.xlabel("Community Rank")
        plt.ylabel(metric.replace('_', ' ').title())
        plt.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for i, bar in enumerate(bars):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f"{height:.3f}", ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Top communities plot saved to {save_path}")
        
        plt.show()
    
    def plot_metric_boxplot(self, 
                          results_df: pd.DataFrame,
                          metrics: List[str],
                          save_path: Optional[Path] = None) -> None:
        """Plot boxplot comparison of multiple metrics.
        
        Args:
            results_df: DataFrame with community analysis results
            metrics: List of metrics to compare
            save_path: Path to save plot (if None, display only)
        """
        # Normalize metrics to [0, 1] for comparison
        normalized_data = []
        for metric in metrics:
            if metric in results_df.columns:
                values = results_df[metric].dropna()
                if values.max() != values.min():
                    normalized = (values - values.min()) / (values.max() - values.min())
                else:
                    normalized = values
                normalized_data.extend([(metric, val) for val in normalized])
        
        if not normalized_data:
            logger.error("No valid metrics found for boxplot")
            return
        
        df_plot = pd.DataFrame(normalized_data, columns=['Metric', 'Value'])
        
        plt.figure(figsize=self.figsize)
        
        sns.boxplot(data=df_plot, x='Metric', y='Value')
        plt.title("Normalized Metric Comparison")
        plt.ylabel("Normalized Value [0, 1]")
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Boxplot saved to {save_path}")
        
        plt.show()
    
    def create_summary_dashboard(self, 
                               results_df: pd.DataFrame,
                               community_sizes: List[int],
                               overlap_distribution: Dict[int, int],
                               save_path: Optional[Path] = None) -> None:
        """Create a comprehensive dashboard with multiple plots.
        
        Args:
            results_df: DataFrame with community analysis results
            community_sizes: List of community sizes
            overlap_distribution: Dictionary with overlap statistics
            save_path: Path to save plot (if None, display only)
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle("Community Analysis Dashboard", fontsize=16)
        
        # 1. Size distribution
        axes[0, 0].hist(community_sizes, bins=30, alpha=0.7, color='steelblue')
        axes[0, 0].set_title("Community Size Distribution")
        axes[0, 0].set_xlabel("Size")
        axes[0, 0].set_ylabel("Count")
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Node overlap
        overlaps = list(overlap_distribution.keys())
        counts = list(overlap_distribution.values())
        axes[0, 1].bar(overlaps, counts, color='lightcoral')
        axes[0, 1].set_title("Node Overlap Distribution")
        axes[0, 1].set_xlabel("Overlaps")
        axes[0, 1].set_ylabel("Nodes")
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Conductance vs Size
        if 'conductance' in results_df.columns and 'size' in results_df.columns:
            axes[0, 2].scatter(results_df['size'], results_df['conductance'], 
                             alpha=0.6, color='green')
            axes[0, 2].set_title("Conductance vs Size")
            axes[0, 2].set_xlabel("Size")
            axes[0, 2].set_ylabel("Conductance")
            axes[0, 2].grid(True, alpha=0.3)
        
        # 4. Modularity distribution
        if 'modularity' in results_df.columns:
            axes[1, 0].hist(results_df['modularity'].dropna(), bins=30, 
                           alpha=0.7, color='orange')
            axes[1, 0].set_title("Modularity Distribution")
            axes[1, 0].set_xlabel("Modularity")
            axes[1, 0].set_ylabel("Count")
            axes[1, 0].grid(True, alpha=0.3)
        
        # 5. Density vs Internal Edges
        if 'density' in results_df.columns and 'internal_edges' in results_df.columns:
            axes[1, 1].scatter(results_df['internal_edges'], results_df['density'], 
                             alpha=0.6, color='purple')
            axes[1, 1].set_title("Density vs Internal Edges")
            axes[1, 1].set_xlabel("Internal Edges")
            axes[1, 1].set_ylabel("Density")
            axes[1, 1].grid(True, alpha=0.3)
        
        # 6. Top 10 communities by size
        top_10 = results_df.nlargest(10, 'size') if 'size' in results_df.columns else results_df.head(10)
        axes[1, 2].bar(range(len(top_10)), top_10['size'] if 'size' in results_df.columns else [1]*len(top_10))
        axes[1, 2].set_title("Top 10 Communities by Size")
        axes[1, 2].set_xlabel("Rank")
        axes[1, 2].set_ylabel("Size")
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Size distribution plot saved to {save_path}")
        
        plt.show()
    
    def plot_node_overlap(self, 
                         overlap_distribution: Dict[int, int],
                         save_path: Optional[Path] = None) -> None:
        """Plot node overlap distribution.
        
        Args:
            overlap_distribution: Dictionary mapping overlap count to number of nodes
            save_path: Path to save plot (if None, display only)
        """
        plt.figure(figsize=self.figsize)
        
        overlaps = list(overlap_distribution.keys())
        counts = list(overlap_distribution.values())
        
        sns.barplot(x=overlaps, y=counts)
        plt.title("Node Overlap Distribution")
        plt.xlabel("Number of Communities a Node Participates In")
        plt.ylabel("Number of Nodes")
        plt.grid(True, alpha=0.3)
        
        # Add percentage labels on bars
        total_nodes = sum(counts)
        for i, count in enumerate(counts):
            percentage = (count / total_nodes) * 100
            plt.text(i, count + max(counts) * 0.01, f"{percentage:.1f}%", 
                    ha='center', va='bottom')
        
        plt.tight_layout()
        
        