# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Integration example showing how to use the categorical family of distmeasures: Match-Mismatch Similarity"""

import numpy as np
import time
from distmeasures import get_distance
from distmeasures.io import prepare_categorical_data_with_mappings
from distmeasures.categorical import match_mismatch_similarity


def example_pure_numpy_usage():
    """Example of using match-mismatch similarity with pre-encoded categorical data."""
    print("=== Pure NumPy Usage (Pre-encoded Data) ===")
    
    # Pre-encoded categorical data (integers)
    # Categories: 0=Red, 1=Blue, 2=Green, 3=Yellow, -1=Missing
    person1 = np.array([0, 1, 2, -1])  # Red hair, Blue eyes, Green shirt, Missing pants
    person2 = np.array([0, 1, 3, 2])   # Red hair, Blue eyes, Yellow shirt, Green pants
    similarity = match_mismatch_similarity(person1, person2)
    print(f"Match-Mismatch similarity between persons: {similarity:.3f}")
    print(f"  Person1: {person1} (2 matches out of 3 valid comparisons)")
    print(f"  Person2: {person2}")
    
    # Point-to-array similarity (one person vs multiple people)
    query_person = np.array([1, 0, 2, 1])  # Blue hair, Red eyes, Green shirt, Blue pants
    people_database = np.array([
        [1, 0, 2, 1],  # Exact match
        [1, 0, 3, 1],  # 3/4 match
        [2, 1, 2, 0],  # 1/4 match
        [-1, -1, -1, -1]  # All missing values
    ])
    similarities = match_mismatch_similarity(query_person, people_database)
    print(f"\nQuery person vs database similarities: {similarities}")
    
    # Pairwise similarities
    pairwise_matrix = match_mismatch_similarity(people_database)
    print(f"\nPairwise similarity matrix:\n{pairwise_matrix}")


def example_with_categorical_file_io():
    """Example of using match-mismatch similarity with string categorical data and file I/O."""
    print("\n=== File I/O Integration with String Categories ===")
    
    # Create sample categorical data with strings (simulating CSV data)
    raw_categorical_data = [
        ["Red", "Blue", "Large", "Cotton"],
        ["Blue", "Green", "Medium", "Silk"],
        ["Red", "Blue", "Large", ""],  # Missing fabric type
        ["Green", "Red", "Small", "Cotton"],
        ["", "Blue", "Medium", "Polyester"],  # Missing color
    ]
    
    print("Raw categorical data (strings):")
    attributes = ["Hair_Color", "Eye_Color", "Size", "Fabric"]
    print(f"{'Sample':>8}: {attributes}")
    for i, row in enumerate(raw_categorical_data):
        print(f"{'Sample' + str(i+1):>8}: {row}")
    
    # Convert to numpy array of strings
    categorical_array = np.array(raw_categorical_data, dtype=object)
    
    # Use prepare_categorical_data to encode strings to integers
    print("\nEncoding categorical data...")
    x_encoded, _, category_mappings, _ = prepare_categorical_data_with_mappings(categorical_array, skip_header=False)
    
    print(f"Encoded data shape: {x_encoded.shape}")
    print(f"Category mappings: {category_mappings}")
    print(f"Encoded data:\n{x_encoded}")
    print("Note: Missing values ('') are encoded as -1")
    
    # Now compute similarities on encoded data
    pairwise_similarities = match_mismatch_similarity(x_encoded)
    print(f"\nPairwise similarities on encoded data:\n{pairwise_similarities}")


def example_axis_operations():
    """Example of axis-specific match-mismatch similarity computations."""
    print("\n=== Axis Operations ===")
    
    # Create sample categorical matrices
    # Samples as rows (axis=0, default): comparing people
    people_attributes = np.array([
        [0, 1, 2],  # Person 1: Category 0, 1, 2
        [1, 1, 2],  # Person 2: Category 1, 1, 2  
        [0, 2, 1]   # Person 3: Category 0, 2, 1
    ])
    
    control_group = np.array([
        [0, 1, 1],  # Control 1
        [1, 2, 2],  # Control 2
        [0, 1, 2]   # Control 3
    ])
    
    print(f"People attributes matrix:\n{people_attributes}")
    print(f"Control group matrix:\n{control_group}")
    
    # Row-wise similarities (person vs person, axis=0, default)
    row_similarities = get_distance("match_mismatch", people_attributes, control_group, axis=0)
    print(f"Person-wise similarities (axis=0): {row_similarities}")
    
    # Column-wise similarities (attribute vs attribute, axis=1)
    col_similarities = get_distance("match_mismatch", people_attributes, control_group, axis=1)
    print(f"Attribute-wise similarities (axis=1): {col_similarities}")
    
    # Pairwise person similarities within people_attributes
    person_pairwise = get_distance("match_mismatch", people_attributes, axis=0)
    print(f"Pairwise person similarities:\n{person_pairwise}")


def example_performance_optimized():
    """Example showing performance-optimized match-mismatch similarity operations."""
    print("\n=== Performance Optimization ===")
    
    # Large categorical dataset (e.g., survey responses, customer profiles)
    n_samples = 1000
    n_attributes = 50
    n_categories = 5
    
    # Generate synthetic categorical data with some missing values
    np.random.seed(42)  # For reproducible results
    large_categorical_array = np.random.randint(0, n_categories, size=(n_samples, n_attributes))
    # Add some missing values (-1)
    missing_mask = np.random.random((n_samples, n_attributes)) < 0.1  # 10% missing
    large_categorical_array[missing_mask] = -1
    
    single_profile = np.random.randint(0, n_categories, size=n_attributes)
    single_profile[np.random.random(n_attributes) < 0.1] = -1  # Add some missing values
    
    print(f"Large categorical array shape: {large_categorical_array.shape}")
    print(f"Single profile shape: {single_profile.shape}")
    print(f"Categories: {n_categories}, Missing values: {np.sum(large_categorical_array == -1)}")
    
    # Efficient point-to-array computation
    start_time = time.time()
    similarities = match_mismatch_similarity(single_profile, large_categorical_array)
    end_time = time.time()
    
    print(f"Computed {similarities.shape[0]} similarities in {end_time - start_time:.4f} seconds")
    print(f"Perfect matches: {np.sum(similarities == 1.0)}")
    print(f"No matches: {np.sum(similarities == 0.0)}")
    print(f"Undefined (NaN): {np.sum(np.isnan(similarities))}")
    print(f"Max similarity: {np.nanmax(similarities):.4f}, Mean similarity: {np.nanmean(similarities):.4f}")
    
    # Efficient pairwise computation (smaller array for demo)
    smaller_categorical_array = np.random.randint(0, n_categories, size=(200, 20))
    smaller_categorical_array[np.random.random((200, 20)) < 0.05] = -1  # 5% missing
    
    start_time = time.time()
    pairwise_similarities = match_mismatch_similarity(smaller_categorical_array)
    end_time = time.time()
    
    print(f"Computed {pairwise_similarities.shape[0]}x{pairwise_similarities.shape[1]} pairwise matrix in {end_time - start_time:.4f} seconds")


def example_error_handling():
    """Example of proper error handling."""
    print("\n=== Error Handling ===")
    
    # Dimension mismatch
    try:
        match_mismatch_similarity([1, 2, 0], [1, 2])
    except ValueError as e:
        print(f"Dimension mismatch error: {e}")
    
    # Invalid input type
    try:
        match_mismatch_similarity({"not": "valid"})
    except TypeError as e:
        print(f"Invalid input type error: {e}")
    
    # Non-integer categorical values (should raise error)
    try:
        match_mismatch_similarity([0.5, 1.7, 2.3], [0.8, 1.1, 2.9])
    except ValueError as e:
        print(f"Non-integer categorical values error: {e}")
    
    # Axis mismatch
    try:
        X = np.array([[1, 0], [2, 1]])  # 2x2
        Y = np.array([[1, 0, 2]])       # 1x3
        match_mismatch_similarity(X, Y, axis=1)
    except ValueError as e:
        print(f"Axis dimension error: {e}")


def example_special_cases():
    """Example of special cases specific to match-mismatch similarity."""
    print("\n=== Special Cases ===")
    
    # All missing values
    all_missing1 = np.array([-1, -1, -1, -1])
    all_missing2 = np.array([-1, -1, -1, -1])
    similarity = match_mismatch_similarity(all_missing1, all_missing2)
    print(f"All missing values similarity: {similarity} (undefined, returns NaN)")
    
    # Identical profiles
    profile1 = np.array([1, 2, 0, 3, 1])
    profile2 = np.array([1, 2, 0, 3, 1])
    similarity = match_mismatch_similarity(profile1, profile2)
    print(f"Identical profiles similarity: {similarity} (should be 1.0)")
    
    # Completely different profiles
    different1 = np.array([0, 1, 2, 3])
    different2 = np.array([3, 2, 1, 0])
    similarity = match_mismatch_similarity(different1, different2)
    print(f"Completely different profiles similarity: {similarity} (should be 0.0)")
    
    # Partial matches with missing values
    partial1 = np.array([1, -1, 2, 0, -1])  # Missing at positions 1, 4
    partial2 = np.array([1, 3, -1, 1, 2])   # Missing at position 2
    similarity = match_mismatch_similarity(partial1, partial2)
    valid_comparisons = np.sum((partial1 != -1) & (partial2 != -1))
    matches = np.sum((partial1 == partial2) & (partial1 != -1) & (partial2 != -1))
    print(f"Partial matches with missing: {similarity:.3f} = {matches}/{valid_comparisons}")
    
    # Single category case
    single1 = np.array([2])
    single2 = np.array([2])
    single3 = np.array([1])
    single_missing = np.array([-1])
    
    print(f"Single category match: {match_mismatch_similarity(single1, single2)}")
    print(f"Single category mismatch: {match_mismatch_similarity(single1, single3)}")
    print(f"Single category with missing: {match_mismatch_similarity(single1, single_missing)}")


def example_customer_segmentation():
    """Example of customer segmentation - a classic categorical analysis application."""
    print("\n=== Customer Segmentation Analysis ===")
    
    # Raw customer data with string categories
    raw_customers = [
        ["Male", "25-34", "Urban", "Premium", "High"],      # Customer 1
        ["Female", "35-44", "Suburban", "Standard", "Medium"], # Customer 2  
        ["Male", "25-34", "Urban", "Premium", "High"],      # Customer 3 (similar to 1)
        ["Female", "45-54", "Rural", "Basic", "Low"],       # Customer 4
        ["Male", "", "Urban", "Premium", ""],               # Customer 5 (missing age, spending)
        ["", "35-44", "Suburban", "Standard", "Medium"],    # Customer 6 (missing gender)
    ]
    
    attributes = ["Gender", "Age_Group", "Location", "Subscription", "Spending"]
    
    print("Raw customer profiles:")
    print(f"{'Customer':>10}: {attributes}")
    for i, profile in enumerate(raw_customers):
        print(f"{'Cust_' + str(i+1):>10}: {profile}")
    
    # Encode categorical data
    customer_array = np.array(raw_customers, dtype=object)
    customers_encoded, _, mappings, _ = prepare_categorical_data_with_mappings(customer_array, skip_header=False)
    
    print("\nCategory mappings:")
    for attr_idx, mapping in mappings.items():
        attr_name = attributes[attr_idx] if isinstance(mappings, dict) else f"Attr_{attr_idx}"
        print(f"  {attr_name}: {mapping}")
    
    print(f"\nEncoded customer data:\n{customers_encoded}")
    
    # Customer similarity analysis
    target_customer_idx = 0  # Customer 1
    target_profile = customers_encoded[target_customer_idx]
    
    other_customers = customers_encoded[1:]  # All other customers
    similarities = match_mismatch_similarity(target_profile, other_customers)
    
    print("\nCustomers similar to Customer 1:")
    for i, sim in enumerate(similarities):
        customer_idx = i + 1  # Adjust for 0-based indexing
        if not np.isnan(sim):
            sim_level = "Very High" if sim >= 0.8 else "High" if sim >= 0.6 else "Medium" if sim >= 0.4 else "Low"
            print(f"  Customer {customer_idx + 1}: {sim:.3f} ({sim_level})")
        else:
            print(f"  Customer {customer_idx + 1}: {sim} (Undefined - no valid comparisons)")
    
    # Full pairwise similarity matrix for segmentation
    customer_similarities = match_mismatch_similarity(customers_encoded)
    
    print("\nCustomer similarity matrix (for segmentation):")
    customer_names = [f"C{i+1}" for i in range(len(raw_customers))]
    print(f"{'':>4}", " ".join(f"{name:>6}" for name in customer_names))
    for i, name in enumerate(customer_names):
        row_str = " ".join(f"{customer_similarities[i, j]:>6.3f}" if not np.isnan(customer_similarities[i, j]) 
                          else f"{'NaN':>6}" for j in range(len(customer_names)))
        print(f"{name:>4} {row_str}")


def example_survey_analysis():
    """Example of survey response analysis using match-mismatch similarity."""
    print("\n=== Survey Response Analysis ===")
    
    # Survey responses - each column represents a different question with Likert scale
    raw_responses = [
        ["Strongly Agree", "Agree", "Disagree", "Excellent", ""],           # Respondent 1
        ["Agree", "Strongly Agree", "Neutral", "Good", "Very Satisfied"],   # Respondent 2
        ["Disagree", "Disagree", "Strongly Disagree", "Poor", "Dissatisfied"], # Respondent 3
        ["Strongly Agree", "Agree", "Disagree", "Excellent", "Satisfied"],  # Respondent 4 (similar to 1)
        ["", "", "", "", ""],  # Respondent 5 - All missing responses
        ["Neutral", "Neutral", "Agree", "Fair", "Neutral"],                 # Respondent 6
    ]
    
    questions = ["Q1_Leadership", "Q2_Teamwork", "Q3_Innovation", "Q4_Communication", "Q5_Satisfaction"]
    
    print("Raw survey responses:")
    print(f"{'Respondent':>12}: {questions}")
    for i, responses in enumerate(raw_responses):
        print(f"{'Resp_' + str(i+1):>12}: {responses}")
    
    # Encode survey responses
    response_array = np.array(raw_responses, dtype=object)
    responses_encoded, _, response_mappings, _ = prepare_categorical_data_with_mappings(response_array, skip_header=False)
    
    print("\nResponse category mappings:")
    # Assuming single column mapping for uniform responses
    if isinstance(response_mappings, dict) and 0 in response_mappings:
        print(f"  Likert Scale: {response_mappings[0]}")
    else:
        print(f"  Column mappings: {response_mappings}")
    
    print(f"\nEncoded responses:\n{responses_encoded}")
    
    # Find respondents with similar opinion patterns
    reference_respondent = 0  # First respondent
    reference_responses = responses_encoded[reference_respondent]
    
    other_responses = responses_encoded[1:]
    opinion_similarities = match_mismatch_similarity(reference_responses, other_responses)
    
    print("\nRespondents with similar opinions to Respondent 1:")
    for i, sim in enumerate(opinion_similarities):
        resp_idx = i + 1
        if not np.isnan(sim):
            agreement_level = "Strong Agreement" if sim >= 0.8 else "Good Agreement" if sim >= 0.6 else "Some Agreement" if sim >= 0.4 else "Little Agreement"
            valid_comparisons = np.sum((reference_responses != -1) & (responses_encoded[resp_idx] != -1))
            matches = np.sum((reference_responses == responses_encoded[resp_idx]) & 
                           (reference_responses != -1) & (responses_encoded[resp_idx] != -1))
            print(f"  Respondent {resp_idx + 1}: {sim:.3f} ({agreement_level}) - {matches}/{valid_comparisons} questions")
        else:
            print(f"  Respondent {resp_idx + 1}: {sim} (No comparable responses)")
    
    # Response pattern clustering analysis
    response_similarities = match_mismatch_similarity(responses_encoded)
    
    print("\nResponse pattern similarity matrix:")
    resp_names = [f"R{i+1}" for i in range(len(raw_responses))]
    print(f"{'':>4}", " ".join(f"{name:>6}" for name in resp_names))
    for i, name in enumerate(resp_names):
        row_str = " ".join(f"{response_similarities[i, j]:>6.3f}" if not np.isnan(response_similarities[i, j]) 
                          else f"{'NaN':>6}" for j in range(len(resp_names)))
        print(f"{name:>4} {row_str}")
    
    # Identify potential response clusters
    print("\nPotential response clusters (similarity > 0.6):")
    clusters_found = False
    for i in range(len(resp_names)):
        for j in range(i + 1, len(resp_names)):
            sim = response_similarities[i, j]
            if not np.isnan(sim) and sim > 0.6:
                print(f"  {resp_names[i]} <-> {resp_names[j]}: {sim:.3f}")
                clusters_found = True
    
    if not clusters_found:
        print("  No strong clusters found (no similarity > 0.6)")


def example_medical_diagnosis_pattern():
    """Example of medical symptom pattern analysis using categorical similarity."""
    print("\n=== Medical Symptom Pattern Analysis ===")
    
    # Patient symptom profiles - each attribute has domain-specific values
    raw_symptoms = [
        ["High", "Dry_Cough", "Low", "Severe", ""],              # Patient 1
        ["High", "Productive_Cough", "Very_Low", "Moderate", "Present"],  # Patient 2 - similar fever pattern
        ["Normal", "None", "Low", "None", "Severe"],             # Patient 3 - different pattern  
        ["High", "Sore_Throat", "Normal", "Severe", ""],         # Patient 4 - similar fever/headache
        ["", "", "", "", ""],                                    # Patient 5 - no data
        ["High", "Productive_Cough", "Very_Low", "Moderate", "Present"],  # Patient 6 - identical to 2
    ]
    
    # Each symptom category has its own domain of possible values:
    # Temperature: Normal, High, Very_High
    # Respiratory: None, Dry_Cough, Productive_Cough, Sore_Throat, Wheezing  
    # Energy: Normal, Low, Very_Low, Exhausted
    # Headache: None, Mild, Moderate, Severe
    # Nausea: None, Mild, Present, Severe
    
    symptoms = ["Temperature", "Respiratory", "Energy_Level", "Headache", "Nausea"]
    
    print("Patient symptom profiles:")
    print(f"{'Patient':>10}: {symptoms}")
    for i, symptom_profile in enumerate(raw_symptoms):
        print(f"{'Pat_' + str(i+1):>10}: {symptom_profile}")
    
    # Encode symptom data
    symptom_array = np.array(raw_symptoms, dtype=object)
    symptoms_encoded, _, symptom_mappings, _ = prepare_categorical_data_with_mappings(symptom_array, skip_header=False)
    
    print("\nSymptom category mappings:")
    for attr_idx, mapping in symptom_mappings.items() if isinstance(symptom_mappings, dict) else enumerate([symptom_mappings]):
        symptom_name = symptoms[attr_idx] if isinstance(symptom_mappings, dict) else f"Symptom_{attr_idx}"
        print(f"  {symptom_name}: {mapping}")
    
    print(f"\nEncoded symptom data:\n{symptoms_encoded}")
    
    # Find patients with similar symptom patterns (for diagnosis support)
    query_patient = 0  # Patient 1
    query_symptoms = symptoms_encoded[query_patient]
    
    other_patients = symptoms_encoded[1:]
    symptom_similarities = match_mismatch_similarity(query_symptoms, other_patients)
    
    print("\nPatients with similar symptoms to Patient 1:")
    for i, sim in enumerate(symptom_similarities):
        patient_idx = i + 1
        if not np.isnan(sim):
            similarity_desc = "Very Similar" if sim >= 0.8 else "Similar" if sim >= 0.6 else "Somewhat Similar" if sim >= 0.4 else "Different"
            valid_symptoms = np.sum((query_symptoms != -1) & (symptoms_encoded[patient_idx] != -1))
            matching_symptoms = np.sum((query_symptoms == symptoms_encoded[patient_idx]) & 
                                     (query_symptoms != -1) & (symptoms_encoded[patient_idx] != -1))
            print(f"  Patient {patient_idx + 1}: {sim:.3f} ({similarity_desc}) - {matching_symptoms}/{valid_symptoms} symptoms")
        else:
            print(f"  Patient {patient_idx + 1}: {sim} (Insufficient data)")
    
    # Full symptom pattern analysis for diagnostic grouping
    patient_similarities = match_mismatch_similarity(symptoms_encoded)
    
    print("\nPatient symptom similarity matrix:")
    patient_names = [f"P{i+1}" for i in range(len(raw_symptoms))]
    print(f"{'':>4}", " ".join(f"{name:>6}" for name in patient_names))
    for i, name in enumerate(patient_names):
        row_str = " ".join(f"{patient_similarities[i, j]:>6.3f}" if not np.isnan(patient_similarities[i, j]) 
                          else f"{'NaN':>6}" for j in range(len(patient_names)))
        print(f"{name:>4} {row_str}")
    
    # Identify potential diagnostic clusters
    print("\nPotential diagnostic groups (high symptom similarity > 0.7):")
    groups_found = False
    for i in range(len(patient_names)):
        for j in range(i + 1, len(patient_names)):
            sim = patient_similarities[i, j]
            if not np.isnan(sim) and sim > 0.7:
                print(f"  {patient_names[i]} <-> {patient_names[j]}: {sim:.3f} (likely same condition)")
                groups_found = True
    
    if not groups_found:
        print("  No strong diagnostic groups found (no similarity > 0.7)")


def example_real_world_integration():
    """Example showing real-world workflow: CSV -> encoding -> similarity analysis."""
    print("\n=== Real-World Workflow: CSV Data Processing ===")
    
    # Simulate CSV data processing workflow
    print("Step 1: Simulating CSV data loading...")
    
    # This would normally be loaded from a CSV file
    csv_like_data = [
        ["Product_Category", "Brand", "Price_Range", "Customer_Rating", "Availability"],  # Header
        ["Electronics", "Apple", "High", "Excellent", "In_Stock"],
        ["Electronics", "Samsung", "Medium", "Good", "In_Stock"], 
        ["Clothing", "Nike", "Medium", "Excellent", ""],  # Missing availability
        ["Electronics", "Apple", "High", "Excellent", "Out_Of_Stock"],
        ["Home", "", "Low", "Fair", "In_Stock"],  # Missing brand
        ["Clothing", "Adidas", "Medium", "Good", "In_Stock"],
    ]
    
    print("Simulated CSV data:")
    for i, row in enumerate(csv_like_data):
        row_type = "Header" if i == 0 else f"Row {i}"
        print(f"  {row_type:>8}: {row}")
    
    print("\nStep 2: Encoding categorical data...")
    # Skip header and convert to numpy array
    data_without_header = csv_like_data[1:]
    data_array = np.array(data_without_header, dtype=object)
    
    # Encode the categorical data
    encoded_data, _, category_mappings, _ = prepare_categorical_data_with_mappings(data_array, skip_header=False)
    
    print("Category mappings:")
    headers = csv_like_data[0]
    for col_idx, mapping in category_mappings.items():
        print(f"  {headers[col_idx]}: {mapping}")
    
    print(f"\nEncoded data:\n{encoded_data}")
    
    print("\nStep 3: Computing product similarities...")
    # Compute product similarities
    product_similarities = match_mismatch_similarity(encoded_data)
    
    print("Product similarity matrix:")
    product_names = [f"Prod{i+1}" for i in range(len(data_without_header))]
    print(f"{'':>8}", " ".join(f"{name:>8}" for name in product_names))
    for i, name in enumerate(product_names):
        row_str = " ".join(f"{product_similarities[i, j]:>8.3f}" if not np.isnan(product_similarities[i, j]) 
                          else f"{'NaN':>8}" for j in range(len(product_names)))
        print(f"{name:>8} {row_str}")
    
    print("\nStep 4: Product recommendation analysis...")
    # Find similar products for recommendation
    target_product = 0  # First product
    target_encoded = encoded_data[target_product]
    
    other_products = encoded_data[1:]
    recommendation_scores = match_mismatch_similarity(target_encoded, other_products)
    
    print(f"Products similar to {product_names[target_product]} (for recommendations):")
    for i, score in enumerate(recommendation_scores):
        product_idx = i + 1
        original_product = data_without_header[product_idx]
        if not np.isnan(score) and score > 0.3:  # Threshold for recommendation
            rec_strength = "Strong" if score >= 0.7 else "Good" if score >= 0.5 else "Weak"
            print(f"  {product_names[product_idx]}: {score:.3f} ({rec_strength}) - {original_product}")
    
    print(f"\nWorkflow complete: Processed {len(data_without_header)} products with {len(headers)} attributes")


if __name__ == "__main__":
    example_pure_numpy_usage()
    example_with_categorical_file_io()
    example_axis_operations()
    example_performance_optimized()
    example_error_handling()
    example_special_cases()
    example_customer_segmentation()
    example_survey_analysis()
    example_medical_diagnosis_pattern()
    example_real_world_integration()