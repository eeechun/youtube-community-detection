# YouTube Community Detection & Analysis

A comprehensive Python framework for analyzing community detection results on the **YouTube social network** dataset. This project evaluates structural definitions of communities using multiple quality metrics, and implements community prediction algorithms including SLPA and Personalized PageRank + Conductance Sweep.

## Dataset

This project uses the **YouTube Social Network and Ground-Truth Communities** dataset from the Stanford SNAP project.

- **Download:** https://snap.stanford.edu/data/com-Youtube.html
- **Nodes:** 1,134,890 (YouTube users)
- **Edges:** 2,987,624 (undirected friendships)
- **Communities:** 16,386 ground-truth user groups

**Citation:**
> J. Yang and J. Leskovec. *Defining and Evaluating Network Communities based on Ground-truth.* ICDM, 2012.

After downloading, place the files in the project directory:
```
ungraph.txt          ← full graph edge list
all.cmty.txt         ← all ground-truth communities
top5000_graph.txt    ← subgraph for top-5000 communities
top5000_groundtruth.txt
```

Then run preprocessing to filter the graph:
```bash
python preprocess.py --graph ungraph.txt --community all.cmty.txt --output filtered_graph.txt
```

## Features

### Core Capabilities
- **Unified Data Loading**: Consistent interface for loading graphs and communities
- **Multiple Metrics**: 13+ community quality metrics including conductance, modularity, ODF variants
- **Parallel Processing**: Multi-process support for large-scale analysis
- **Flexible Configuration**: Pydantic-based configuration management
- **Rich Visualization**: Comprehensive plotting and dashboard generation
- **Multiple Output Formats**: CSV, JSON, and Pickle support

### Supported Metrics

#### Basic Metrics
- Community size distribution
- Internal density
- Average degree
- Coverage analysis

#### Connectivity Metrics  
- Conductance
- Expansion
- Cut ratio
- Normalized cut

#### Quality Metrics
- Modularity
- Maximum/Average/Flake Out-Degree Fraction (ODF)
- Triangle Participation Ratio (TPR)
- Fraction Over Median Degree (FOMD)

#### Overlap Metrics
- Node overlap statistics
- Overlapping modularity (requires CDlib)
- Coverage on subgraphs

## Installation

### Requirements
```bash
pip install networkx pandas numpy matplotlib seaborn tqdm pydantic
```

### Optional Dependencies
```bash
pip install cdlib  # For overlapping modularity calculation
```

## Quick Start

### Basic Usage
```python
from analysis import CommunityAnalyzer

# Initialize analyzer
analyzer = CommunityAnalyzer('ungraph.txt', 'all.cmty.txt')

# Run complete analysis
results = analyzer.analyze()

# Get overall statistics
print(f"Coverage: {results['overall']['coverage']:.4f}")
print(f"Total communities: {results['overall']['total_communities']}")
```

### Command Line Interface
```bash
# Basic analysis
python main.py ungraph.txt all.cmty.txt

# Analysis with visualization
python main.py ungraph.txt all.cmty.txt --mode visual

# Custom analysis with specific metrics
python main.py ungraph.txt all.cmty.txt --mode custom --metrics conductance modularity density

# Parallel processing with 8 cores
python main.py ungraph.txt all.cmty.txt --processes 8

# Filter small communities
python main.py ungraph.txt all.cmty.txt --min-size 10
```

### Advanced Configuration
```python
from analysis import CommunityAnalyzer
from analysis.community_analyzer import AnalysisConfig

# Custom configuration
config = AnalysisConfig(
    use_parallel=True,
    n_processes=8,
    min_community_size=5,
    output_format="json"
)

analyzer = CommunityAnalyzer('ungraph.txt', 'all.cmty.txt', config)
results = analyzer.analyze()
```

## File Formats

### Edge List Format
```
# Comments start with #
1 2
1 3
2 4
...
```

### Community Format
```
1 2 3 4
5 6 7
8 9 10 11 12
...
```
Each line represents one community with space-separated node IDs.

## Module Structure

```
project/
├── core/                    # Core functionality
│   ├── data_loader.py      # Unified data loading
│   ├── graph_utils.py      # Graph utility functions
│   └── community_scorer.py # Core scoring engine
├── metrics/                # Metric calculators
│   ├── basic_metrics.py    # Basic statistics
│   ├── connectivity_metrics.py # Connectivity measures
│   ├── quality_metrics.py  # Quality measures
│   └── overlap_metrics.py  # Overlap analysis
├── analysis/               # High-level analysis
│   ├── community_analyzer.py # Main analyzer
│   └── visualization.py    # Plotting utilities
├── utils/                  # Utilities
│   └── parallel_utils.py   # Parallel processing
└── main.py                 # Command line interface
```

## API Reference

### CommunityAnalyzer

Main interface for community analysis.

```python
class CommunityAnalyzer:
    def __init__(self, edge_file, community_file, config=None)
    def analyze(self, metrics=None) -> Dict
    def analyze_all_communities() -> List[CommunityAnalysisResult]
    def analyze_overall() -> OverallAnalysisResult
    def get_top_communities(metric="size", top_k=10) -> List
    def save_results(results, output_path=None) -> None
```

### Configuration Options

```python
class AnalysisConfig:
    use_parallel: bool = True      # Enable parallel processing
    n_processes: int = 4           # Number of processes
    min_community_size: int = 2    # Minimum community size
    output_format: str = "csv"     # Output format
    save_results: bool = True      # Auto-save results
```

### Metric Calculators

Each metric module provides specialized calculators:

```python
# Basic metrics
basic = BasicMetrics(graph)
stats = basic.calculate_community_stats(community)

# Connectivity metrics  
connectivity = ConnectivityMetrics(graph)
result = connectivity.calculate_all_connectivity(community)

# Quality metrics
quality = QualityMetrics(graph)
result = quality.calculate_all_quality(community)

# Overlap metrics
overlap = OverlapMetrics(graph)
coverage = overlap.calculate_coverage(communities)
```

## Visualization

### Available Plots
- Community size distribution
- Node overlap distribution  
- Metric distributions and correlations
- Scatter plots for metric comparison
- Top communities ranking
- Comprehensive dashboard

### Example Usage
```python
from analysis import CommunityVisualizer
import pandas as pd

# Load results
df = pd.DataFrame(results['communities'])
visualizer = CommunityVisualizer()

# Create plots
visualizer.plot_size_distribution(df['size'].tolist())
visualizer.plot_correlation_matrix(df)
visualizer.create_summary_dashboard(df, sizes, overlap_stats)
```

## Performance Considerations

### Memory Usage
- Use parallel processing for large datasets
- Consider batch processing for very large communities
- Filter small communities to reduce computation

### Optimization Tips
```python
# For large graphs
config = AnalysisConfig(
    use_parallel=True,
    n_processes=cpu_count(),
    min_community_size=10  # Filter small communities
)

# For memory-constrained environments
config = AnalysisConfig(
    use_parallel=False,
    min_community_size=5
)
```

## Error Handling

The framework includes robust error handling:
- File validation and existence checks
- Graph and community data validation
- Graceful degradation for missing dependencies
- Comprehensive logging

## Examples

### Example 1: Basic Analysis
```python
from analysis import CommunityAnalyzer

analyzer = CommunityAnalyzer('network.txt', 'communities.txt')
results = analyzer.analyze()

print(f"Graph has {results['overall']['graph_nodes']} nodes")
print(f"Found {results['overall']['total_communities']} communities")
print(f"Coverage: {results['overall']['coverage']:.4f}")
```

### Example 2: Top Communities
```python
# Get top 10 communities by modularity
top_communities = analyzer.get_top_communities('modularity', 10)

for i, community in enumerate(top_communities):
    print(f"Rank {i+1}: Size={community.size}, Modularity={community.modularity:.4f}")
```

### Example 3: Custom Metrics
```python
from metrics import QualityMetrics

quality = QualityMetrics(graph)
community = {1, 2, 3, 4, 5}

modularity = quality.calculate_modularity(community)
max_odf = quality.calculate_max_odf(community)
tpr = quality.calculate_triangle_participation_ratio(community)

print(f"Modularity: {modularity:.4f}")
print(f"Max ODF: {max_odf:.4f}")
print(f"TPR: {tpr:.4f}")
```

## Migration from Original Code

This refactored version replaces the original scattered files:

| Original File | New Location |
|---------------|-------------|
| `community.py` | `metrics/basic_metrics.py` + `analysis/visualization.py` |
| `connectivity.py` | `metrics/connectivity_metrics.py` + `utils/parallel_utils.py` |
| `coverage.py` | `metrics/overlap_metrics.py` |
| `coverage_filter.py` | `metrics/overlap_metrics.py` |
| `main.py` | `analysis/community_analyzer.py` |
| `modularity.py` | `metrics/overlap_metrics.py` |
| `modularity_filter.py` | `metrics/overlap_metrics.py` |

### Key Improvements
- Eliminated code duplication
- Unified data loading
- Consistent error handling
- Better configuration management
- Cleaner API design
- Comprehensive documentation

## Contributing

1. Follow the coding standards outlined in the project
2. Use Google-style docstrings
3. Include type hints for all functions
4. Add tests for new functionality
5. Update documentation as needed

## License

This project is available under the MIT License.