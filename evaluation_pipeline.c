#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include <ctype.h>

#define MAX_COMMUNITIES 10000
#define MAX_LINE_LENGTH 1024
#define MAX_NEIGHBORS 1000
#define EPSILON 1e-6
#define MAX_ITERATIONS 1000
#define HASH_SIZE 1000003  // Large prime number for hash table
#define MAX_LABELS_PER_NODE 100
#define MAX_JSON_DEPTH 10

// Hash table entry for node ID mapping
typedef struct HashEntry {
    int node_id;
    int index;
    struct HashEntry* next;
} HashEntry;

// Graph structure using adjacency list
typedef struct {
    int* neighbors;
    int degree;
    int capacity;
} Node;

typedef struct {
    Node* nodes;
    int num_nodes;
    int num_edges;
    int* node_ids;          // Map from array index to node ID
    HashEntry** id_to_index; // Hash table for node ID to index mapping
    int nodes_capacity;     // Current capacity of nodes array
} Graph;

// Community structure
typedef struct {
    int* nodes;
    int size;
    int capacity;
} Community;

// SLPA label structure
typedef struct {
    int label;
    int count;
} Label;

// SLPA node structure
typedef struct {
    Label* labels;
    int num_labels;
    int capacity;
} SLPANode;

// JSON parsing structure for SLPA communities
typedef struct {
    char* data;
    int pos;
    int length;
} JSONParser;

// Function prototypes
Graph* create_graph();
void free_graph(Graph* g);
int hash_function(int node_id);
int add_node(Graph* g, int node_id);
void add_edge(Graph* g, int from, int to);
int get_node_index(Graph* g, int node_id);
void resize_graph(Graph* g);
Graph* load_graph_from_file(const char* filename);
Community** load_communities_from_file(const char* filename, int* num_communities);
Community** load_slpa_communities_from_json(const char* filename, int* num_communities);
void free_communities(Community** communities, int num_communities);
double* personalized_pagerank(Graph* g, int seed_index, double alpha, double epsilon);
double conductance(Graph* g, int* community, int comm_size);
int* predict_community(Graph* g, int seed_index, int* result_size);
double f1_score(int* pred, int pred_size, int* truth, int truth_size, Graph* g);
double evaluate_communities_parallel(Graph* g, Community** ground_truth, int num_gt, 
                                   Community** predictions, int num_pred, int num_threads);
void print_progress(int current, int total);

// SLPA algorithm functions
Community** slpa_algorithm(Graph* g, double threshold, int max_iterations, int* num_communities);
void slpa_initialize(Graph* g, SLPANode* slpa_nodes);
void slpa_iteration(Graph* g, SLPANode* slpa_nodes);
void slpa_post_process(Graph* g, SLPANode* slpa_nodes, double threshold, 
                      Community*** communities, int* num_communities);
void add_label(SLPANode* node, int label);
int get_most_frequent_label(SLPANode* node);
int* get_labels_above_threshold(SLPANode* node, double threshold, int* count);

// JSON parsing functions
JSONParser* create_json_parser(const char* filename);
void free_json_parser(JSONParser* parser);
void skip_whitespace(JSONParser* parser);
int parse_json_array(JSONParser* parser, Community*** communities, int* num_communities);
int parse_json_community(JSONParser* parser, Community* community);
int parse_json_number(JSONParser* parser);

// Hash function for node IDs
int hash_function(int node_id) {
    return ((unsigned int)node_id) % HASH_SIZE;
}

// Create a new graph
Graph* create_graph() {
    Graph* g = (Graph*)malloc(sizeof(Graph));
    g->nodes_capacity = 1000; // Start with smaller capacity, grow as needed
    g->nodes = (Node*)calloc(g->nodes_capacity, sizeof(Node));
    g->node_ids = (int*)malloc(g->nodes_capacity * sizeof(int));
    g->id_to_index = (HashEntry**)calloc(HASH_SIZE, sizeof(HashEntry*));
    g->num_nodes = 0;
    g->num_edges = 0;
    
    return g;
}

// Resize graph arrays when needed
void resize_graph(Graph* g) {
    int old_capacity = g->nodes_capacity;
    g->nodes_capacity *= 2;
    
    // Resize nodes array
    g->nodes = (Node*)realloc(g->nodes, g->nodes_capacity * sizeof(Node));
    g->node_ids = (int*)realloc(g->node_ids, g->nodes_capacity * sizeof(int));
    
    // Initialize new nodes
    for (int i = old_capacity; i < g->nodes_capacity; i++) {
        g->nodes[i].neighbors = NULL;
        g->nodes[i].degree = 0;
        g->nodes[i].capacity = 0;
    }
}

// Free graph memory
void free_graph(Graph* g) {
    if (!g) return;
    
    // Free adjacency lists
    for (int i = 0; i < g->num_nodes; i++) {
        if (g->nodes[i].neighbors) {
            free(g->nodes[i].neighbors);
        }
    }
    
    // Free hash table
    for (int i = 0; i < HASH_SIZE; i++) {
        HashEntry* entry = g->id_to_index[i];
        while (entry) {
            HashEntry* next = entry->next;
            free(entry);
            entry = next;
        }
    }
    
    free(g->nodes);
    free(g->node_ids);
    free(g->id_to_index);
    free(g);
}

// Get node index from node ID using hash table
int get_node_index(Graph* g, int node_id) {
    int hash = hash_function(node_id);
    HashEntry* entry = g->id_to_index[hash];
    
    while (entry) {
        if (entry->node_id == node_id) {
            return entry->index;
        }
        entry = entry->next;
    }
    
    return -1; // Not found
}

// Add a node to the graph
int add_node(Graph* g, int node_id) {
    // Check if node already exists
    int existing_index = get_node_index(g, node_id);
    if (existing_index != -1) {
        return existing_index;
    }
    
    // Resize graph if needed
    if (g->num_nodes >= g->nodes_capacity) {
        resize_graph(g);
    }
    
    // Add new node
    int index = g->num_nodes;
    g->node_ids[index] = node_id;
    g->nodes[index].neighbors = (int*)malloc(MAX_NEIGHBORS * sizeof(int));
    g->nodes[index].degree = 0;
    g->nodes[index].capacity = MAX_NEIGHBORS;
    
    // Add to hash table
    int hash = hash_function(node_id);
    HashEntry* new_entry = (HashEntry*)malloc(sizeof(HashEntry));
    new_entry->node_id = node_id;
    new_entry->index = index;
    new_entry->next = g->id_to_index[hash];
    g->id_to_index[hash] = new_entry;
    
    g->num_nodes++;
    return index;
}

// Add an edge to the graph
void add_edge(Graph* g, int from, int to) {
    int from_idx = add_node(g, from);
    int to_idx = add_node(g, to);
    
    if (from_idx == -1 || to_idx == -1) return;
    
    // Check if edge already exists
    for (int i = 0; i < g->nodes[from_idx].degree; i++) {
        if (g->nodes[from_idx].neighbors[i] == to_idx) {
            return; // Edge already exists
        }
    }
    
    // Add edge from -> to
    if (g->nodes[from_idx].degree >= g->nodes[from_idx].capacity) {
        g->nodes[from_idx].capacity *= 2;
        g->nodes[from_idx].neighbors = (int*)realloc(g->nodes[from_idx].neighbors, 
                                                   g->nodes[from_idx].capacity * sizeof(int));
    }
    g->nodes[from_idx].neighbors[g->nodes[from_idx].degree++] = to_idx;
    
    // Add edge to -> from (undirected graph)
    if (from_idx != to_idx) { // Avoid self-loops
        if (g->nodes[to_idx].degree >= g->nodes[to_idx].capacity) {
            g->nodes[to_idx].capacity *= 2;
            g->nodes[to_idx].neighbors = (int*)realloc(g->nodes[to_idx].neighbors, 
                                                     g->nodes[to_idx].capacity * sizeof(int));
        }
        g->nodes[to_idx].neighbors[g->nodes[to_idx].degree++] = from_idx;
    }
    
    g->num_edges++;
}

// Load graph from edge list file
Graph* load_graph_from_file(const char* filename) {
    FILE* file = fopen(filename, "r");
    if (!file) {
        printf("Error: Cannot open file %s\n", filename);
        return NULL;
    }
    
    Graph* g = create_graph();
    char line[MAX_LINE_LENGTH];
    int from, to;
    int edges_loaded = 0;
    
    printf("Loading graph from %s...\n", filename);
    
    while (fgets(line, sizeof(line), file)) {
        // Skip comments and empty lines
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        
        if (sscanf(line, "%d %d", &from, &to) == 2) {
            add_edge(g, from, to);
            edges_loaded++;
            
            if (edges_loaded % 10000 == 0) {
                printf("Loaded %d edges...\r", edges_loaded);
                fflush(stdout);
            }
        }
    }
    
    fclose(file);
    printf("\nGraph loaded: %d nodes, %d edges\n", g->num_nodes, g->num_edges);
    return g;
}

// Load communities from file
Community** load_communities_from_file(const char* filename, int* num_communities) {
    FILE* file = fopen(filename, "r");
    if (!file) {
        printf("Error: Cannot open file %s\n", filename);
        return NULL;
    }
    
    Community** communities = (Community**)malloc(MAX_COMMUNITIES * sizeof(Community*));
    char line[MAX_LINE_LENGTH];
    *num_communities = 0;
    
    printf("Loading communities from %s...\n", filename);
    
    while (fgets(line, sizeof(line), file) && *num_communities < MAX_COMMUNITIES) {
        // Skip comments and empty lines
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        
        Community* comm = (Community*)malloc(sizeof(Community));
        comm->nodes = (int*)malloc(1000 * sizeof(int));
        comm->capacity = 1000;
        comm->size = 0;
        
        // Parse space-separated node IDs
        char* token = strtok(line, " \t\n\r");
        while (token != NULL) {
            int node_id = atoi(token);
            
            if (comm->size >= comm->capacity) {
                comm->capacity *= 2;
                comm->nodes = (int*)realloc(comm->nodes, comm->capacity * sizeof(int));
            }
            
            comm->nodes[comm->size++] = node_id;
            token = strtok(NULL, " \t\n\r");
        }
        
        if (comm->size > 0) {
            communities[*num_communities] = comm;
            (*num_communities)++;
        } else {
            free(comm->nodes);
            free(comm);
        }
    }
    
    fclose(file);
    printf("Loaded %d communities\n", *num_communities);
    return communities;
}

// JSON parser implementation
JSONParser* create_json_parser(const char* filename) {
    FILE* file = fopen(filename, "r");
    if (!file) {
        printf("Error: Cannot open JSON file %s\n", filename);
        return NULL;
    }
    
    // Get file size
    fseek(file, 0, SEEK_END);
    long file_size = ftell(file);
    fseek(file, 0, SEEK_SET);
    
    JSONParser* parser = (JSONParser*)malloc(sizeof(JSONParser));
    parser->data = (char*)malloc(file_size + 1);
    parser->length = fread(parser->data, 1, file_size, file);
    parser->data[parser->length] = '\0';
    parser->pos = 0;
    
    fclose(file);
    return parser;
}

void free_json_parser(JSONParser* parser) {
    if (parser) {
        free(parser->data);
        free(parser);
    }
}

void skip_whitespace(JSONParser* parser) {
    while (parser->pos < parser->length && isspace(parser->data[parser->pos])) {
        parser->pos++;
    }
}

int parse_json_number(JSONParser* parser) {
    skip_whitespace(parser);
    
    int number = 0;
    int sign = 1;
    
    if (parser->pos < parser->length && parser->data[parser->pos] == '-') {
        sign = -1;
        parser->pos++;
    }
    
    while (parser->pos < parser->length && isdigit(parser->data[parser->pos])) {
        number = number * 10 + (parser->data[parser->pos] - '0');
        parser->pos++;
    }
    
    return sign * number;
}

int parse_json_community(JSONParser* parser, Community* community) {
    skip_whitespace(parser);
    
    if (parser->pos >= parser->length || parser->data[parser->pos] != '[') {
        return 0; // Expected '['
    }
    parser->pos++; // Skip '['
    
    community->size = 0;
    community->capacity = 100;
    community->nodes = (int*)malloc(community->capacity * sizeof(int));
    
    skip_whitespace(parser);
    
    // Handle empty array
    if (parser->pos < parser->length && parser->data[parser->pos] == ']') {
        parser->pos++;
        return 1;
    }
    
    while (parser->pos < parser->length) {
        skip_whitespace(parser);
        
        // Parse number
        int node_id = parse_json_number(parser);
        
        // Resize if needed
        if (community->size >= community->capacity) {
            community->capacity *= 2;
            community->nodes = (int*)realloc(community->nodes, community->capacity * sizeof(int));
        }
        
        community->nodes[community->size++] = node_id;
        
        skip_whitespace(parser);
        
        if (parser->pos < parser->length && parser->data[parser->pos] == ',') {
            parser->pos++; // Skip ','
        } else if (parser->pos < parser->length && parser->data[parser->pos] == ']') {
            parser->pos++; // Skip ']'
            break;
        } else {
            return 0; // Invalid format
        }
    }
    
    return 1;
}

int parse_json_array(JSONParser* parser, Community*** communities, int* num_communities) {
    skip_whitespace(parser);
    
    if (parser->pos >= parser->length || parser->data[parser->pos] != '[') {
        return 0; // Expected '['
    }
    parser->pos++; // Skip '['
    
    *communities = (Community**)malloc(MAX_COMMUNITIES * sizeof(Community*));
    *num_communities = 0;
    
    skip_whitespace(parser);
    
    // Handle empty array
    if (parser->pos < parser->length && parser->data[parser->pos] == ']') {
        parser->pos++;
        return 1;
    }
    
    while (parser->pos < parser->length && *num_communities < MAX_COMMUNITIES) {
        skip_whitespace(parser);
        
        Community* community = (Community*)malloc(sizeof(Community));
        
        if (!parse_json_community(parser, community)) {
            free(community);
            return 0;
        }
        
        if (community->size > 0) {
            (*communities)[*num_communities] = community;
            (*num_communities)++;
        } else {
            free(community->nodes);
            free(community);
        }
        
        skip_whitespace(parser);
        
        if (parser->pos < parser->length && parser->data[parser->pos] == ',') {
            parser->pos++; // Skip ','
        } else if (parser->pos < parser->length && parser->data[parser->pos] == ']') {
            parser->pos++; // Skip ']'
            break;
        } else {
            return 0; // Invalid format
        }
    }
    
    return 1;
}

// Load SLPA communities from JSON file
Community** load_slpa_communities_from_json(const char* filename, int* num_communities) {
    printf("Loading SLPA communities from %s...\n", filename);
    
    JSONParser* parser = create_json_parser(filename);
    if (!parser) {
        return NULL;
    }
    
    Community** communities = NULL;
    *num_communities = 0;
    
    if (!parse_json_array(parser, &communities, num_communities)) {
        printf("Error: Failed to parse JSON file\n");
        free_json_parser(parser);
        return NULL;
    }
    
    free_json_parser(parser);
    printf("Loaded %d SLPA communities\n", *num_communities);
    return communities;
}

// SLPA Algorithm Implementation
void add_label(SLPANode* node, int label) {
    // Find if label already exists
    for (int i = 0; i < node->num_labels; i++) {
        if (node->labels[i].label == label) {
            node->labels[i].count++;
            return;
        }
    }
    
    // Add new label
    if (node->num_labels >= node->capacity) {
        node->capacity *= 2;
        node->labels = (Label*)realloc(node->labels, node->capacity * sizeof(Label));
    }
    
    node->labels[node->num_labels].label = label;
    node->labels[node->num_labels].count = 1;
    node->num_labels++;
}

int get_most_frequent_label(SLPANode* node) {
    if (node->num_labels == 0) return -1;
    
    int max_count = 0;
    int most_frequent = node->labels[0].label;
    
    for (int i = 0; i < node->num_labels; i++) {
        if (node->labels[i].count > max_count) {
            max_count = node->labels[i].count;
            most_frequent = node->labels[i].label;
        }
    }
    
    return most_frequent;
}

int* get_labels_above_threshold(SLPANode* node, double threshold, int* count) {
    *count = 0;
    int* labels = (int*)malloc(node->num_labels * sizeof(int));
    
    // Calculate total count
    int total_count = 0;
    for (int i = 0; i < node->num_labels; i++) {
        total_count += node->labels[i].count;
    }
    
    // Find labels above threshold
    for (int i = 0; i < node->num_labels; i++) {
        double frequency = (double)node->labels[i].count / total_count;
        if (frequency >= threshold) {
            labels[*count] = node->labels[i].label;
            (*count)++;
        }
    }
    
    return labels;
}

void slpa_initialize(Graph* g, SLPANode* slpa_nodes) {
    for (int i = 0; i < g->num_nodes; i++) {
        slpa_nodes[i].labels = (Label*)malloc(MAX_LABELS_PER_NODE * sizeof(Label));
        slpa_nodes[i].capacity = MAX_LABELS_PER_NODE;
        slpa_nodes[i].num_labels = 0;
        
        // Each node starts with its own label (node ID)
        add_label(&slpa_nodes[i], g->node_ids[i]);
    }
}

void slpa_iteration(Graph* g, SLPANode* slpa_nodes) {
    // Create random order for node processing
    int* order = (int*)malloc(g->num_nodes * sizeof(int));
    for (int i = 0; i < g->num_nodes; i++) {
        order[i] = i;
    }
    
    // Shuffle the order
    for (int i = g->num_nodes - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        int temp = order[i];
        order[i] = order[j];
        order[j] = temp;
    }
    
    // Process nodes in parallel (but maintain randomness within chunks)
    #pragma omp parallel for schedule(dynamic, 100)
    for (int idx = 0; idx < g->num_nodes; idx++) {
        int i = order[idx];
        
        if (g->nodes[i].degree == 0) continue;
        
        // Collect labels from neighbors
        int* neighbor_labels = (int*)malloc(g->nodes[i].degree * sizeof(int));
        
        for (int j = 0; j < g->nodes[i].degree; j++) {
            int neighbor = g->nodes[i].neighbors[j];
            neighbor_labels[j] = get_most_frequent_label(&slpa_nodes[neighbor]);
        }
        
        // Randomly select one label from neighbors (thread-safe random)
        if (g->nodes[i].degree > 0) {
            unsigned int seed = (unsigned int)(i + omp_get_thread_num() * 1000 + time(NULL));
            int random_idx = rand_r(&seed) % g->nodes[i].degree;
            int selected_label = neighbor_labels[random_idx];
            
            // Thread-safe label addition
            #pragma omp critical
            {
                add_label(&slpa_nodes[i], selected_label);
            }
        }
        
        free(neighbor_labels);
    }
    
    free(order);
}

void slpa_post_process(Graph* g, SLPANode* slpa_nodes, double threshold, 
                      Community*** communities, int* num_communities) {
    // Create communities based on labels above threshold
    *communities = (Community**)malloc(MAX_COMMUNITIES * sizeof(Community*));
    *num_communities = 0;
    
    // Use a hash table to group nodes by labels
    typedef struct LabelGroup {
        int label;
        int* nodes;
        int size;
        int capacity;
        struct LabelGroup* next;
    } LabelGroup;
    
    LabelGroup* label_groups[HASH_SIZE];
    for (int i = 0; i < HASH_SIZE; i++) {
        label_groups[i] = NULL;
    }
    
    // Process each node
    for (int i = 0; i < g->num_nodes; i++) {
        int label_count;
        int* node_labels = get_labels_above_threshold(&slpa_nodes[i], threshold, &label_count);
        
        for (int j = 0; j < label_count; j++) {
            int label = node_labels[j];
            int hash = hash_function(label);
            
            // Find or create label group
            LabelGroup* group = label_groups[hash];
            while (group && group->label != label) {
                group = group->next;
            }
            
            if (!group) {
                // Create new group
                group = (LabelGroup*)malloc(sizeof(LabelGroup));
                group->label = label;
                group->nodes = (int*)malloc(100 * sizeof(int));
                group->size = 0;
                group->capacity = 100;
                group->next = label_groups[hash];
                label_groups[hash] = group;
            }
            
            // Add node to group
            if (group->size >= group->capacity) {
                group->capacity *= 2;
                group->nodes = (int*)realloc(group->nodes, group->capacity * sizeof(int));
            }
            group->nodes[group->size++] = g->node_ids[i];
        }
        
        free(node_labels);
    }
    
    // Convert label groups to communities
    for (int i = 0; i < HASH_SIZE && *num_communities < MAX_COMMUNITIES; i++) {
        LabelGroup* group = label_groups[i];
        while (group && *num_communities < MAX_COMMUNITIES) {
            if (group->size > 1) { // Only consider communities with more than 1 node
                Community* community = (Community*)malloc(sizeof(Community));
                community->nodes = (int*)malloc(group->size * sizeof(int));
                community->size = group->size;
                community->capacity = group->size;
                
                memcpy(community->nodes, group->nodes, group->size * sizeof(int));
                
                (*communities)[*num_communities] = community;
                (*num_communities)++;
            }
            
            LabelGroup* next = group->next;
            free(group->nodes);
            free(group);
            group = next;
        }
    }
}

// Main SLPA algorithm
Community** slpa_algorithm(Graph* g, double threshold, int max_iterations, int* num_communities) {
    printf("Running SLPA algorithm with threshold=%.2f, max_iterations=%d...\n", 
           threshold, max_iterations);
    printf("Using parallel processing for SLPA iterations...\n");
    
    SLPANode* slpa_nodes = (SLPANode*)malloc(g->num_nodes * sizeof(SLPANode));
    
    // Initialize
    slpa_initialize(g, slpa_nodes);
    
    // Main iterations
    for (int iter = 0; iter < max_iterations; iter++) {
        slpa_iteration(g, slpa_nodes);
        
        if ((iter + 1) % 10 == 0) {
            printf("SLPA iteration %d/%d completed\r", iter + 1, max_iterations);
            fflush(stdout);
        }
    }
    printf("\n");
    
    // Post-processing
    Community** communities;
    slpa_post_process(g, slpa_nodes, threshold, &communities, num_communities);
    
    // Cleanup
    for (int i = 0; i < g->num_nodes; i++) {
        free(slpa_nodes[i].labels);
    }
    free(slpa_nodes);
    
    printf("SLPA completed: found %d communities\n", *num_communities);
    return communities;
}

// Free communities memory
void free_communities(Community** communities, int num_communities) {
    if (!communities) return;
    
    for (int i = 0; i < num_communities; i++) {
        if (communities[i]) {
            free(communities[i]->nodes);
            free(communities[i]);
        }
    }
    free(communities);
}

// Compute personalized PageRank
double* personalized_pagerank(Graph* g, int seed_index, double alpha, double epsilon) {
    int n = g->num_nodes;
    double* r = (double*)calloc(n, sizeof(double));
    double* p = (double*)calloc(n, sizeof(double));
    double* p_new = (double*)calloc(n, sizeof(double));
    
    // Initialize
    r[seed_index] = 1.0;
    p[seed_index] = 1.0;
    
    for (int iter = 0; iter < MAX_ITERATIONS; iter++) {
        // Parallel computation of p_new = alpha * M * p + (1 - alpha) * r
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++) {
            p_new[i] = (1.0 - alpha) * r[i];
            
            // Add contributions from neighbors
            for (int j = 0; j < g->nodes[i].degree; j++) {
                int neighbor = g->nodes[i].neighbors[j];
                if (g->nodes[neighbor].degree > 0) {
                    p_new[i] += alpha * p[neighbor] / g->nodes[neighbor].degree;
                }
            }
        }
        
        // Parallel convergence check
        double diff = 0.0;
        #pragma omp parallel for reduction(+:diff)
        for (int i = 0; i < n; i++) {
            diff += fabs(p_new[i] - p[i]);
        }
        
        // Swap arrays
        double* temp = p;
        p = p_new;
        p_new = temp;
        
        if (diff < epsilon) {
            break;
        }
    }
    
    free(r);
    free(p_new);
    return p;
}

// Compute conductance of a community
double conductance(Graph* g, int* community, int comm_size) {
    if (comm_size == 0 || comm_size == g->num_nodes) {
        return 1.0;
    }
    
    // Create lookup table for community membership
    int* in_community = (int*)calloc(g->num_nodes, sizeof(int));
    for (int i = 0; i < comm_size; i++) {
        int node_idx = get_node_index(g, community[i]);
        if (node_idx >= 0) {
            in_community[node_idx] = 1;
        }
    }
    
    int cut = 0;
    int volume = 0;
    
    // Parallel computation of cut and volume
    #pragma omp parallel for reduction(+:cut,volume)
    for (int i = 0; i < comm_size; i++) {
        int node_idx = get_node_index(g, community[i]);
        if (node_idx < 0) continue;
        
        volume += g->nodes[node_idx].degree;
        
        for (int j = 0; j < g->nodes[node_idx].degree; j++) {
            int neighbor = g->nodes[node_idx].neighbors[j];
            if (!in_community[neighbor]) {
                cut++;
            }
        }
    }
    
    free(in_community);
    
    int total_volume = 2 * g->num_edges;
    int min_volume = (volume < total_volume - volume) ? volume : total_volume - volume;
    
    return (min_volume > 0) ? (double)cut / min_volume : 1.0;
}

// Comparison function for qsort (descending order)
int compare_node_scores(const void* a, const void* b) {
    typedef struct {
        int node_idx;
        double score_ratio;
    } NodeScore;
    
    NodeScore* nodeA = (NodeScore*)a;
    NodeScore* nodeB = (NodeScore*)b;
    
    if (nodeB->score_ratio > nodeA->score_ratio) return 1;
    if (nodeB->score_ratio < nodeA->score_ratio) return -1;
    return 0;
}

// Predict community using PageRank-based method
int* predict_community(Graph* g, int seed_index, int* result_size) {
    double* pr = personalized_pagerank(g, seed_index, 0.85, EPSILON);
    
    // Create array of (node_index, score/degree) pairs
    typedef struct {
        int node_idx;
        double score_ratio;
    } NodeScore;
    
    NodeScore* scored_nodes = (NodeScore*)malloc(g->num_nodes * sizeof(NodeScore));
    
    // Parallel computation of score ratios
    #pragma omp parallel for
    for (int i = 0; i < g->num_nodes; i++) {
        scored_nodes[i].node_idx = i;
        double degree = (g->nodes[i].degree > 0) ? g->nodes[i].degree : 1.0;
        scored_nodes[i].score_ratio = pr[i] / degree;
    }
    
    // Sort by score ratio (descending) - qsort is generally more efficient than bubble sort
    qsort(scored_nodes, g->num_nodes, sizeof(NodeScore), compare_node_scores);
    
    // Find community by detecting local minimum in conductance
    int* temp_community = (int*)malloc(g->num_nodes * sizeof(int));
    double* conductance_scores = (double*)malloc(g->num_nodes * sizeof(double));
    
    // Parallel computation of conductance scores
    #pragma omp parallel for
    for (int k = 1; k <= g->num_nodes; k++) {
        for (int i = 0; i < k; i++) {
            temp_community[i] = g->node_ids[scored_nodes[i].node_idx];
        }
        
        conductance_scores[k-1] = conductance(g, temp_community, k);
    }
    
    // Sequential search for local minimum (this part needs to be sequential)
    for (int k = 3; k <= g->num_nodes; k++) {
        // Check for local minimum (with minimum steps constraint)
        if (k > 10) {
            if (conductance_scores[k-1] > conductance_scores[k-2] && 
                conductance_scores[k-2] < conductance_scores[k-3]) {
                *result_size = k - 1;
                int* result = (int*)malloc(*result_size * sizeof(int));
                for (int i = 0; i < *result_size; i++) {
                    result[i] = g->node_ids[scored_nodes[i].node_idx];
                }
                
                free(pr);
                free(scored_nodes);
                free(temp_community);
                free(conductance_scores);
                return result;
            }
        }
    }
    
    // If no local minimum found, return all nodes
    *result_size = g->num_nodes;
    int* result = (int*)malloc(*result_size * sizeof(int));
    for (int i = 0; i < *result_size; i++) {
        result[i] = g->node_ids[scored_nodes[i].node_idx];
    }
    
    free(pr);
    free(scored_nodes);
    free(temp_community);
    free(conductance_scores);
    return result;
}

// Compute F1 score between two communities
double f1_score(int* pred, int pred_size, int* truth, int truth_size, Graph* g) {
    if (pred_size == 0 && truth_size == 0) return 1.0;
    if (pred_size == 0 || truth_size == 0) return 0.0;
    
    // Create hash sets for faster lookup
    // We'll use a simple approach: create arrays and sort them for binary search
    
    // Sort predicted nodes
    int* pred_sorted = (int*)malloc(pred_size * sizeof(int));
    memcpy(pred_sorted, pred, pred_size * sizeof(int));
    
    // Simple sorting (could use qsort for better performance)
    for (int i = 0; i < pred_size - 1; i++) {
        for (int j = i + 1; j < pred_size; j++) {
            if (pred_sorted[j] < pred_sorted[i]) {
                int temp = pred_sorted[i];
                pred_sorted[i] = pred_sorted[j];
                pred_sorted[j] = temp;
            }
        }
    }
    
    // Count intersection
    int intersection = 0;
    for (int i = 0; i < truth_size; i++) {
        // Binary search in sorted predicted array
        int left = 0, right = pred_size - 1;
        while (left <= right) {
            int mid = (left + right) / 2;
            if (pred_sorted[mid] == truth[i]) {
                intersection++;
                break;
            } else if (pred_sorted[mid] < truth[i]) {
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
    }
    
    free(pred_sorted);
    
    double precision = (double)intersection / pred_size;
    double recall = (double)intersection / truth_size;
    
    if (precision + recall == 0) return 0.0;
    return 2.0 * precision * recall / (precision + recall);
}

// Print progress bar
void print_progress(int current, int total) {
    int width = 50;
    float progress = (float)current / total;
    int pos = width * progress;
    
    printf("\r[");
    for (int i = 0; i < width; i++) {
        if (i < pos) printf("=");
        else if (i == pos) printf(">");
        else printf(" ");
    }
    printf("] %d/%d (%.1f%%)", current, total, progress * 100);
    fflush(stdout);
}

// Parallel community evaluation
double evaluate_communities_parallel(Graph* g, Community** ground_truth, int num_gt, 
                                   Community** predictions, int num_pred, int num_threads) {
    printf("Evaluating %d ground truth communities against %d predictions...\n", num_gt, num_pred);
    printf("Using %d threads for parallel evaluation\n", num_threads);
    
    double* scores = (double*)malloc(num_gt * sizeof(double));
    
    omp_set_num_threads(num_threads);
    
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < num_gt; i++) {
        double best_f1 = 0.0;
        
        for (int j = 0; j < num_pred; j++) {
            double f1 = f1_score(predictions[j]->nodes, predictions[j]->size,
                                ground_truth[i]->nodes, ground_truth[i]->size, g);
            if (f1 > best_f1) {
                best_f1 = f1;
            }
        }
        
        scores[i] = best_f1;
        
        #pragma omp critical
        {
            static int completed = 0;
            completed++;
            if (completed % 10 == 0 || completed == num_gt) {
                print_progress(completed, num_gt);
            }
        }
    }
    
    printf("\n");
    
    // Calculate average
    double sum = 0.0;
    for (int i = 0; i < num_gt; i++) {
        sum += scores[i];
    }
    
    double avg_f1 = sum / num_gt;
    free(scores);
    return avg_f1;
}

// Main function
int main(int argc, char* argv[]) {
    if (argc < 3) {
        printf("Usage: %s <graph_file> <groundtruth_file> [slpa_json_file] [num_threads]\n", argv[0]);
        printf("  graph_file      - Edge list file\n");
        printf("  groundtruth_file - Ground truth communities file\n");
        printf("  slpa_json_file  - Optional SLPA communities JSON file\n");
        printf("  num_threads     - Number of threads for parallel processing\n");
        return 1;
    }
    
    const char* graph_file = argv[1];
    const char* groundtruth_file = argv[2];
    const char* slpa_file = (argc > 3 && strlen(argv[3]) > 0 && strcmp(argv[3], "none") != 0) ? argv[3] : NULL;
    int num_threads = (argc > 4) ? atoi(argv[4]) : omp_get_max_threads();
    
    // Seed random number generator
    srand(time(NULL));
    
    printf("=== Community Detection Evaluation Pipeline (C) ===\n");
    printf("Graph file: %s\n", graph_file);
    printf("Ground truth file: %s\n", groundtruth_file);
    if (slpa_file) {
        printf("SLPA file: %s\n", slpa_file);
    }
    printf("Number of threads: %d\n\n", num_threads);
    
    // Load data
    clock_t start_time = clock();
    
    Graph* g = load_graph_from_file(graph_file);
    if (!g) {
        printf("Failed to load graph\n");
        return 1;
    }
    
    int num_gt_communities;
    Community** ground_truth = load_communities_from_file(groundtruth_file, &num_gt_communities);
    if (!ground_truth) {
        printf("Failed to load ground truth communities\n");
        free_graph(g);
        return 1;
    }
    
    clock_t load_time = clock();
    double load_duration = ((double)(load_time - start_time)) / CLOCKS_PER_SEC;
    printf("Data loading completed in %.2f seconds\n\n", load_duration);
    
    // Dictionary to store all results
    typedef struct {
        char name[64];
        double f1_score;
        double eval_time;
        int num_communities;
    } EvaluationResult;
    
    EvaluationResult results[10];
    int num_results = 0;
    
    // Evaluate SLPA if file provided
    if (slpa_file) {
        printf("=== Evaluating SLPA ===\n");
        
        int num_slpa_communities;
        Community** slpa_communities = load_slpa_communities_from_json(slpa_file, &num_slpa_communities);
        
        if (slpa_communities) {
            clock_t slpa_eval_start = clock();
            
            double slpa_f1 = evaluate_communities_parallel(g, ground_truth, num_gt_communities,
                                                         slpa_communities, num_slpa_communities, num_threads);
            
            clock_t slpa_eval_end = clock();
            double slpa_eval_time = ((double)(slpa_eval_end - slpa_eval_start)) / CLOCKS_PER_SEC;
            
            strcpy(results[num_results].name, "SLPA (from file)");
            results[num_results].f1_score = slpa_f1;
            results[num_results].eval_time = slpa_eval_time;
            results[num_results].num_communities = num_slpa_communities;
            num_results++;
            
            printf("SLPA Results:\n");
            printf("  Average F1 Score: %.4f\n", slpa_f1);
            printf("  Evaluation time: %.2f seconds\n", slpa_eval_time);
            printf("  Communities: %d\n\n", num_slpa_communities);
            
            free_communities(slpa_communities, num_slpa_communities);
        } else {
            printf("Warning: Could not load SLPA communities from file\n\n");
        }
    }
    
    // Run SLPA algorithm
    printf("=== Running SLPA Algorithm ===\n");
    clock_t slpa_run_start = clock();
    
    int num_slpa_computed;
    Community** slpa_computed = slpa_algorithm(g, 0.1, 100, &num_slpa_computed);
    
    clock_t slpa_run_end = clock();
    double slpa_run_time = ((double)(slpa_run_end - slpa_run_start)) / CLOCKS_PER_SEC;
    
    if (slpa_computed) {
        clock_t slpa_eval_start = clock();
        
        double slpa_computed_f1 = evaluate_communities_parallel(g, ground_truth, num_gt_communities,
                                                              slpa_computed, num_slpa_computed, num_threads);
        
        clock_t slpa_eval_end = clock();
        double slpa_eval_time = ((double)(slpa_eval_end - slpa_eval_start)) / CLOCKS_PER_SEC;
        
        strcpy(results[num_results].name, "SLPA (computed)");
        results[num_results].f1_score = slpa_computed_f1;
        results[num_results].eval_time = slpa_eval_time;
        results[num_results].num_communities = num_slpa_computed;
        num_results++;
        
        printf("SLPA Computed Results:\n");
        printf("  Algorithm runtime: %.2f seconds\n", slpa_run_time);
        printf("  Average F1 Score: %.4f\n", slpa_computed_f1);
        printf("  Evaluation time: %.2f seconds\n", slpa_eval_time);
        printf("  Communities found: %d\n\n", num_slpa_computed);
        
        free_communities(slpa_computed, num_slpa_computed);
    }
    
    // Test PageRank community prediction
    printf("=== PageRank Community Prediction ===\n");
    
    // Use all communities for fair comparison with SLPA
    int max_test_communities = num_gt_communities;
    Community** predicted_communities = (Community**)malloc(max_test_communities * sizeof(Community*));
    
    printf("Predicting communities for %d seeds...\n", max_test_communities);
    
    clock_t pagerank_start = clock();
    
    for (int i = 0; i < max_test_communities; i++) {
        if (ground_truth[i]->size > 0) {
            int seed_id = ground_truth[i]->nodes[0];
            int seed_index = get_node_index(g, seed_id);
            
            if (seed_index >= 0) {
                int pred_size;
                int* predicted_nodes = predict_community(g, seed_index, &pred_size);
                
                Community* pred_comm = (Community*)malloc(sizeof(Community));
                pred_comm->nodes = predicted_nodes;
                pred_comm->size = pred_size;
                pred_comm->capacity = pred_size;
                
                predicted_communities[i] = pred_comm;
            } else {
                // Fallback: single node community
                Community* pred_comm = (Community*)malloc(sizeof(Community));
                pred_comm->nodes = (int*)malloc(sizeof(int));
                pred_comm->nodes[0] = seed_id;
                pred_comm->size = 1;
                pred_comm->capacity = 1;
                
                predicted_communities[i] = pred_comm;
            }
        }
        
        // Show progress every 10% or every 10 communities, whichever is more frequent
        int progress_interval = (max_test_communities < 100) ? 10 : max_test_communities / 10;
        if ((i + 1) % progress_interval == 0 || i + 1 == max_test_communities) {
            print_progress(i + 1, max_test_communities);
        }
    }
    printf("\n");
    
    clock_t pagerank_end = clock();
    double pagerank_run_time = ((double)(pagerank_end - pagerank_start)) / CLOCKS_PER_SEC;
    
    // Evaluate predictions against ALL ground truth communities
    clock_t eval_start = clock();
    
    double avg_f1 = evaluate_communities_parallel(g, ground_truth, num_gt_communities, 
                                                predicted_communities, max_test_communities, num_threads);
    
    clock_t eval_end = clock();
    double eval_duration = ((double)(eval_end - eval_start)) / CLOCKS_PER_SEC;
    
    strcpy(results[num_results].name, "PageRank");
    results[num_results].f1_score = avg_f1;
    results[num_results].eval_time = eval_duration;
    results[num_results].num_communities = max_test_communities;
    num_results++;
    
    printf("PageRank Results:\n");
    printf("  Algorithm runtime: %.2f seconds\n", pagerank_run_time);
    printf("  Average F1 Score: %.4f\n", avg_f1);
    printf("  Evaluation time: %.2f seconds\n", eval_duration);
    // Results Summary
    printf("\n=== Results Summary ===\n");
    printf("%-20s %10s %12s %15s\n", "Method", "F1 Score", "Eval Time", "Communities");
    printf("%-20s %10s %12s %15s\n", "------", "--------", "---------", "-----------");
    
    double best_f1 = 0.0;
    char best_method[64] = "";
    
    for (int i = 0; i < num_results; i++) {
        printf("%-20s %10.4f %12.2fs %15d\n", 
               results[i].name, 
               results[i].f1_score, 
               results[i].eval_time,
               results[i].num_communities);
        
        if (results[i].f1_score > best_f1) {
            best_f1 = results[i].f1_score;
            strcpy(best_method, results[i].name);
        }
    }
    
    printf("\nBest performing method: %s (F1 = %.4f)\n", best_method, best_f1);
    
    double total_time = ((double)(eval_end - start_time)) / CLOCKS_PER_SEC;
    printf("\nTotal execution time: %.2f seconds\n", total_time);
    
    // Save results to file
    FILE* results_file = fopen("evaluation_results.txt", "w");
    if (results_file) {
        fprintf(results_file, "Community Detection Evaluation Results\n");
        fprintf(results_file, "=====================================\n\n");
        fprintf(results_file, "Graph: %s\n", graph_file);
        fprintf(results_file, "Ground Truth: %s\n", groundtruth_file);
        if (slpa_file) {
            fprintf(results_file, "SLPA File: %s\n", slpa_file);
        }
        fprintf(results_file, "Threads: %d\n\n", num_threads);
        
        fprintf(results_file, "%-20s %10s %12s %15s\n", "Method", "F1 Score", "Eval Time", "Communities");
        fprintf(results_file, "%-20s %10s %12s %15s\n", "------", "--------", "---------", "-----------");
        
        for (int i = 0; i < num_results; i++) {
            fprintf(results_file, "%-20s %10.4f %12.2fs %15d\n", 
                   results[i].name, 
                   results[i].f1_score, 
                   results[i].eval_time,
                   results[i].num_communities);
        }
        
        fprintf(results_file, "\nBest method: %s (F1 = %.4f)\n", best_method, best_f1);
        fprintf(results_file, "Total time: %.2f seconds\n", total_time);
        
        fclose(results_file);
        printf("Detailed results saved to evaluation_results.txt\n");
    }
    
    // Cleanup
    free_graph(g);
    free_communities(ground_truth, num_gt_communities);
    free_communities(predicted_communities, max_test_communities);
    
    return 0;
}