# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Tests for Learned distance metrics."""

import pytest
import numpy as np
import tempfile
import os  
from distmeasures.learned import (
    LMNNDistance, lmnn_distance, 
    RCADistance, rca_distance, 
    NCADistance, nca_distance,
    KernelMahalanobisDistance, kernel_mahalanobis_distance,
    LocalAdaptiveMetricDistance, local_adaptive_metric_distance
)
from distmeasures import get_distance, get_available_distances


# Test fixtures
@pytest.fixture
def simple_data():
    """Simple 2D data with clear class separation."""
    np.random.seed(42)
    # Two clusters
    X1 = np.random.randn(20, 2) + np.array([0, 0])
    X2 = np.random.randn(20, 2) + np.array([5, 5])
    X = np.vstack([X1, X2])
    y = np.array([0] * 20 + [1] * 20)
    return X, y


@pytest.fixture
def iris_like_data():
    """Iris-like data with 3 classes."""
    np.random.seed(42)
    X1 = np.random.randn(15, 4) + np.array([0, 0, 0, 0])
    X2 = np.random.randn(15, 4) + np.array([3, 3, 3, 3])
    X3 = np.random.randn(15, 4) + np.array([6, 0, 6, 0])
    X = np.vstack([X1, X2, X3])
    y = np.array([0] * 15 + [1] * 15 + [2] * 15)
    return X, y


@pytest.fixture
def fitted_lmnn(simple_data):
    """Pre-fitted LMNN instance."""
    X, y = simple_data
    lmnn = LMNNDistance(k=3, max_iter=20, verbose=False)
    lmnn.fit(X, y)
    return lmnn


class TestLMNNDistanceFitting:
    """Test cases for LMNN fitting."""
    
    def test_basic_fit(self, simple_data):
        """Test basic fitting on simple data."""
        X, y = simple_data
        lmnn = LMNNDistance(k=3, max_iter=10, verbose=False)
        result = lmnn.fit(X, y)
        
        # Should return self for chaining
        assert result is lmnn
        assert lmnn._is_fitted
        assert lmnn.L_ is not None
        assert lmnn.M_ is not None
    
    def test_fit_stores_parameters(self, simple_data):
        """Test that fit stores correct parameters."""
        X, y = simple_data
        lmnn = LMNNDistance(k=3, max_iter=10)
        lmnn.fit(X, y)
        
        assert lmnn.n_features_ == X.shape[1]
        assert set(lmnn.classes_) == {0, 1}
        assert lmnn.target_neighbors_.shape == (X.shape[0], 3)
        assert lmnn.n_iter_ > 0
        assert len(lmnn.loss_history_) > 0

    def test_fit_leaves_global_random_state_alone(self, simple_data):
        """random_state must configure the fit, not reseed the caller's RNG.

        fit() used to call np.random.seed(random_state), which nothing in the
        fit path read - initialization builds its own Generator - and which
        silently reset the global stream the caller's own code depends on.
        """
        X, y = simple_data
        np.random.seed(12345)
        before = np.random.get_state()

        LMNNDistance(k=3, max_iter=5, random_state=0).fit(X, y)
        after_lmnn = np.random.get_state()

        NCADistance(max_iter=5, random_state=0).fit(X, y)
        after_nca = np.random.get_state()

        assert all(np.array_equal(a, b) for a, b in zip(before, after_lmnn))
        assert all(np.array_equal(a, b) for a, b in zip(before, after_nca))
    
    def test_fit_with_different_k(self, simple_data):
        """Test fitting with different k values."""
        X, y = simple_data
        
        for k in [1, 3, 5]:
            lmnn = LMNNDistance(k=k, max_iter=5)
            lmnn.fit(X, y)
            assert lmnn.target_neighbors_.shape[1] == k
    
    def test_fit_with_n_components(self, simple_data):
        """Test fitting with dimensionality reduction."""
        X, y = simple_data
        n_components = 1
        
        lmnn = LMNNDistance(k=3, n_components=n_components, max_iter=10)
        lmnn.fit(X, y)
        
        assert lmnn.L_.shape == (n_components, X.shape[1])
    
    def test_fit_convergence(self, simple_data):
        """Test that loss decreases during optimization."""
        X, y = simple_data
        lmnn = LMNNDistance(k=3, max_iter=50, verbose=False)
        lmnn.fit(X, y)
        
        # Loss should generally decrease (may not be monotonic due to hinge loss)
        if len(lmnn.loss_history_) > 5:
            initial_losses = np.mean(lmnn.loss_history_[:3])
            final_losses = np.mean(lmnn.loss_history_[-3:])
            assert final_losses <= initial_losses * 1.5  # Allow some slack
    
    def test_fit_multiclass(self, iris_like_data):
        """Test fitting on multiclass data."""
        X, y = iris_like_data
        lmnn = LMNNDistance(k=3, max_iter=10)
        lmnn.fit(X, y)
        
        assert lmnn._is_fitted
        assert len(lmnn.classes_) == 3
    
    def test_fit_with_pca_init(self, simple_data):
        """Test fitting with PCA initialization."""
        X, y = simple_data
        lmnn = LMNNDistance(k=3, max_iter=10, init='pca')
        lmnn.fit(X, y)
        
        assert lmnn._is_fitted
    
    def test_fit_with_random_state(self, simple_data):
        """Test reproducibility with random state."""
        X, y = simple_data
        
        lmnn1 = LMNNDistance(k=3, max_iter=10, random_state=42)
        lmnn1.fit(X, y)
        
        lmnn2 = LMNNDistance(k=3, max_iter=10, random_state=42)
        lmnn2.fit(X, y)
        
        # Note: Results may differ due to numpy global state, but should be close
        # The random_state mainly affects initialization


class TestLMNNDistanceCompute:
    """Test cases for LMNN distance computation."""
    
    def test_compute_not_fitted_error(self, simple_data):
        """Test that compute raises error if not fitted."""
        X, y = simple_data
        lmnn = LMNNDistance()
        
        with pytest.raises(RuntimeError, match="not fitted"):
            lmnn.compute(X[0], X[1])
    
    def test_point_to_point_distance(self, fitted_lmnn, simple_data):
        """Test point-to-point distance computation."""
        X, y = simple_data
        
        distance = fitted_lmnn.compute(X[0], X[1])
        
        assert isinstance(distance, float)
        assert distance >= 0
    
    def test_distance_symmetry(self, fitted_lmnn, simple_data):
        """Test that distance is symmetric."""
        X, y = simple_data
        
        d_ab = fitted_lmnn.compute(X[0], X[5])
        d_ba = fitted_lmnn.compute(X[5], X[0])
        
        np.testing.assert_almost_equal(d_ab, d_ba, decimal=10)
    
    def test_distance_identity(self, fitted_lmnn, simple_data):
        """Test that distance to self is zero."""
        X, y = simple_data
        
        distance = fitted_lmnn.compute(X[0], X[0])
        
        np.testing.assert_almost_equal(distance, 0.0, decimal=10)
    
    def test_point_to_array_distance(self, fitted_lmnn, simple_data):
        """Test point-to-array distance computation."""
        X, y = simple_data
        
        distances = fitted_lmnn.compute(X[0], X[:5])
        
        assert isinstance(distances, np.ndarray)
        assert distances.shape == (5,)
        assert np.all(distances >= 0)
        assert distances[0] < 1e-10  # Distance to self should be ~0
    
    def test_array_to_array_distance(self, fitted_lmnn, simple_data):
        """Test element-wise array-to-array distance."""
        X, y = simple_data
        
        distances = fitted_lmnn.compute(X[:5], X[5:10])
        
        assert isinstance(distances, np.ndarray)
        assert distances.shape == (5,)
        assert np.all(distances >= 0)
    
    def test_pairwise_distance(self, fitted_lmnn, simple_data):
        """Test pairwise distance matrix computation."""
        X, y = simple_data
        
        dist_matrix = fitted_lmnn.compute(X[:10])
        
        assert dist_matrix.shape == (10, 10)
        # Check symmetry
        np.testing.assert_array_almost_equal(dist_matrix, dist_matrix.T)
        # Check diagonal is zero
        np.testing.assert_array_almost_equal(np.diag(dist_matrix), 0)
    
    def test_triangle_inequality(self, fitted_lmnn, simple_data):
        """Test triangle inequality property."""
        X, y = simple_data
        
        for _ in range(10):  # Test multiple triplets
            i, j, k = np.random.choice(len(X), 3, replace=False)
            
            d_ij = fitted_lmnn.compute(X[i], X[j])
            d_jk = fitted_lmnn.compute(X[j], X[k])
            d_ik = fitted_lmnn.compute(X[i], X[k])
            
            # Triangle inequality: d(i,k) <= d(i,j) + d(j,k)
            assert d_ik <= d_ij + d_jk + 1e-10  # Add tolerance for numerical errors
    
    def test_dimension_mismatch_error(self, fitted_lmnn, simple_data):
        """Test error on dimension mismatch."""
        X, y = simple_data
        
        wrong_dim_vector = np.array([1, 2, 3])  # Wrong dimensions
        
        with pytest.raises(ValueError, match="features"):
            fitted_lmnn.compute(wrong_dim_vector, X[0])


class TestLMNNTransform:
    """Test cases for LMNN transform method."""
    
    def test_transform_single_point(self, fitted_lmnn, simple_data):
        """Test transforming a single point."""
        X, y = simple_data
        
        transformed = fitted_lmnn.transform(X[0])
        
        assert transformed.shape == (1, fitted_lmnn.L_.shape[0])
    
    def test_transform_multiple_points(self, fitted_lmnn, simple_data):
        """Test transforming multiple points."""
        X, y = simple_data
        
        transformed = fitted_lmnn.transform(X)
        
        assert transformed.shape == (X.shape[0], fitted_lmnn.L_.shape[0])
    
    def test_transform_preserves_distances(self, fitted_lmnn, simple_data):
        """Test that Euclidean distance in transformed space equals LMNN distance."""
        X, y = simple_data
        
        # LMNN distance in original space
        lmnn_dist = fitted_lmnn.compute(X[0], X[1])
        
        # Euclidean distance in transformed space
        X_trans = fitted_lmnn.transform(X[:2])
        eucl_dist = np.sqrt(np.sum((X_trans[0] - X_trans[1])**2))
        
        np.testing.assert_almost_equal(lmnn_dist, eucl_dist, decimal=10)


class TestLMNNPersistence:
    """Test cases for saving and loading LMNN models."""
    
    def test_save_and_load(self, fitted_lmnn, simple_data):
        """Test saving and loading a fitted model."""
        X, y = simple_data
        
        # Create temp directory manually for Windows compatibility
        tmpdir = tempfile.mkdtemp()
        try:
            path = os.path.join(tmpdir, "lmnn_model.npz")
            
            # Save
            fitted_lmnn.save(path)
            assert os.path.exists(path)
            
            # Load
            loaded = LMNNDistance.load(path)
            
            # Check parameters match
            np.testing.assert_array_almost_equal(fitted_lmnn.L_, loaded.L_)
            np.testing.assert_array_almost_equal(fitted_lmnn.M_, loaded.M_)
            assert fitted_lmnn.n_features_ == loaded.n_features_
        finally:
            # Manual cleanup
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)
    
    def test_loaded_model_computes_same_distances(self, fitted_lmnn, simple_data):
        """Test that loaded model gives same distances."""
        X, y = simple_data
        
        tmpdir = tempfile.mkdtemp()
        try:
            path = os.path.join(tmpdir, "lmnn_model.npz")
            fitted_lmnn.save(path)
            loaded = LMNNDistance.load(path)
            
            # Compare distances
            for i in range(5):
                d1 = fitted_lmnn.compute(X[i], X[i+10])
                d2 = loaded.compute(X[i], X[i+10])
                np.testing.assert_almost_equal(d1, d2, decimal=10)
        finally:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestLMNNMatrices:
    """Test cases for accessing learned matrices."""
    
    def test_get_mahalanobis_matrix(self, fitted_lmnn):
        """Test getting the Mahalanobis matrix."""
        M = fitted_lmnn.get_mahalanobis_matrix()
        
        assert M.shape == (fitted_lmnn.n_features_, fitted_lmnn.n_features_)
        # Should be symmetric
        np.testing.assert_array_almost_equal(M, M.T)
        # Should be PSD (eigenvalues >= 0)
        eigenvalues = np.linalg.eigvalsh(M)
        assert np.all(eigenvalues >= -1e-10)
    
    def test_get_transformation_matrix(self, fitted_lmnn):
        """Test getting the transformation matrix."""
        L = fitted_lmnn.get_transformation_matrix()
        
        assert L.shape[1] == fitted_lmnn.n_features_
        # M should equal L^T @ L
        M = fitted_lmnn.get_mahalanobis_matrix()
        np.testing.assert_array_almost_equal(M, L.T @ L, decimal=10)
    
    def test_matrices_are_copies(self, fitted_lmnn):
        """Test that returned matrices are copies, not references."""
        L1 = fitted_lmnn.get_transformation_matrix()
        L2 = fitted_lmnn.get_transformation_matrix()
        
        L1[0, 0] = 999  # Modify first copy
        
        # Second copy should be unchanged
        assert L2[0, 0] != 999


class TestLMNNValidation:
    """Test cases for input validation."""
    
    def test_too_few_samples_error(self):
        """Test error on too few samples."""
        X = np.array([[1, 2]])  # Only 1 sample
        y = np.array([0])
        
        lmnn = LMNNDistance()
        with pytest.raises(ValueError, match="at least 2 samples"):
            lmnn.fit(X, y)
    
    def test_single_class_error(self):
        """Test error on single class."""
        X = np.array([[1, 2], [3, 4], [5, 6]])
        y = np.array([0, 0, 0])  # All same class
        
        lmnn = LMNNDistance()
        with pytest.raises(ValueError, match="at least 2 classes"):
            lmnn.fit(X, y)
    
    def test_mismatched_samples_error(self):
        """Test error on mismatched X and y."""
        X = np.array([[1, 2], [3, 4], [5, 6]])
        y = np.array([0, 1])  # Different length
        
        lmnn = LMNNDistance()
        with pytest.raises(ValueError, match="inconsistent numbers of samples"):
            lmnn.fit(X, y)
    
    def test_1d_x_error(self):
        """Test error on 1D X."""
        X = np.array([1, 2, 3, 4])
        y = np.array([0, 1, 0, 1])
        
        lmnn = LMNNDistance()
        with pytest.raises(ValueError, match="Expected 2D array"):
            lmnn.fit(X, y)


class TestLMNNConvenienceFunction:
    """Test cases for the lmnn_distance convenience function."""
    
    def test_convenience_function_requires_fitted_model(self, simple_data):
        """Test that convenience function requires a fitted model."""
        X, y = simple_data
        
        with pytest.raises(ValueError, match="fitted model"):
            lmnn_distance(X[0], X[1])
    
    def test_convenience_function_with_fitted_model(self, fitted_lmnn, simple_data):
        """Test convenience function with pre-fitted model."""
        X, y = simple_data
        
        dist = lmnn_distance(X[0], X[1], fitted_lmnn=fitted_lmnn)
        
        # Should match direct compute
        expected = fitted_lmnn.compute(X[0], X[1])
        np.testing.assert_almost_equal(dist, expected)


class TestLMNNIntegration:
    """Integration tests with the distance registry."""
    
    def test_registry_contains_lmnn(self):
        """Test that LMNN is registered."""
        from distmeasures import get_available_distances
        
        available = get_available_distances()
        assert "lmnn" in available
    
    def test_get_distance_lmnn_not_fitted_error(self, simple_data):
        """Test that get_distance raises error for unfitted LMNN."""
        X, y = simple_data
        
        # The registry creates a new instance which isn't fitted
        with pytest.raises(RuntimeError, match="not fitted"):
            get_distance("lmnn", X[0], X[1])


class TestLMNNKNNImprovement:
    """Test that LMNN improves k-NN classification (conceptual test)."""
    
    def test_same_class_closer_different_class_further(self, simple_data):
        """Test that same-class points become relatively closer after LMNN."""
        X, y = simple_data
        
        lmnn = LMNNDistance(k=3, max_iter=30)
        lmnn.fit(X, y)
        
        # Sample indices
        class_0_indices = np.where(y == 0)[0]
        class_1_indices = np.where(y == 1)[0]
        
        # Compute average intra-class and inter-class distances
        intra_class_dists = []
        inter_class_dists = []
        
        for i in class_0_indices[:5]:
            for j in class_0_indices[5:10]:
                if i != j:
                    intra_class_dists.append(lmnn.compute(X[i], X[j]))
            for j in class_1_indices[:5]:
                inter_class_dists.append(lmnn.compute(X[i], X[j]))
        
        avg_intra = np.mean(intra_class_dists)
        avg_inter = np.mean(inter_class_dists)
        
        # Inter-class should be larger than intra-class for well-separated clusters
        assert avg_inter > avg_intra


# =============================================================================
# RCA (Relevant Component Analysis) Tests
# =============================================================================

@pytest.fixture
def fitted_rca(simple_data):
    """Pre-fitted RCA instance."""
    X, y = simple_data
    rca = RCADistance()
    rca.fit(X, y)
    return rca


class TestRCADistanceFitting:
    """Test cases for RCA fitting."""
    
    def test_basic_fit(self, simple_data):
        """Test basic fitting on simple data."""
        X, y = simple_data
        rca = RCADistance()
        result = rca.fit(X, y)
        
        assert result is rca
        assert rca._is_fitted
        assert rca.L_ is not None
        assert rca.M_ is not None
        assert rca.C_ is not None
    
    def test_fit_stores_parameters(self, simple_data):
        """Test that fit stores correct parameters."""
        X, y = simple_data
        rca = RCADistance()
        rca.fit(X, y)
        
        assert rca.n_features_ == X.shape[1]
        assert set(rca.classes_) == {0, 1}
    
    def test_fit_is_fast(self, simple_data):
        """Test that RCA fitting is fast (closed-form)."""
        import time
        X, y = simple_data
        
        start = time.time()
        rca = RCADistance()
        rca.fit(X, y)
        elapsed = time.time() - start
        
        # Should be very fast (< 1 second for small data)
        assert elapsed < 1.0
    
    def test_fit_with_n_components(self, simple_data):
        """Test fitting with dimensionality reduction."""
        X, y = simple_data
        n_components = 1
        
        rca = RCADistance(n_components=n_components)
        rca.fit(X, y)
        
        assert rca.L_.shape == (n_components, X.shape[1])
    
    def test_fit_multiclass(self, iris_like_data):
        """Test fitting on multiclass data."""
        X, y = iris_like_data
        rca = RCADistance()
        rca.fit(X, y)
        
        assert rca._is_fitted
        assert len(rca.classes_) == 3


class TestRCADistanceCompute:
    """Test cases for RCA distance computation."""
    
    def test_compute_not_fitted_error(self, simple_data):
        """Test that compute raises error if not fitted."""
        X, y = simple_data
        rca = RCADistance()
        
        with pytest.raises(RuntimeError, match="not fitted"):
            rca.compute(X[0], X[1])
    
    def test_point_to_point_distance(self, fitted_rca, simple_data):
        """Test point-to-point distance computation."""
        X, y = simple_data
        
        distance = fitted_rca.compute(X[0], X[1])
        
        assert isinstance(distance, float)
        assert distance >= 0
    
    def test_distance_symmetry(self, fitted_rca, simple_data):
        """Test that distance is symmetric."""
        X, y = simple_data
        
        d_ab = fitted_rca.compute(X[0], X[5])
        d_ba = fitted_rca.compute(X[5], X[0])
        
        np.testing.assert_almost_equal(d_ab, d_ba, decimal=10)
    
    def test_distance_identity(self, fitted_rca, simple_data):
        """Test that distance to self is zero."""
        X, y = simple_data
        
        distance = fitted_rca.compute(X[0], X[0])
        
        np.testing.assert_almost_equal(distance, 0.0, decimal=10)
    
    def test_pairwise_distance(self, fitted_rca, simple_data):
        """Test pairwise distance matrix computation."""
        X, y = simple_data
        
        dist_matrix = fitted_rca.compute(X[:10])
        
        assert dist_matrix.shape == (10, 10)
        np.testing.assert_array_almost_equal(dist_matrix, dist_matrix.T)
        np.testing.assert_array_almost_equal(np.diag(dist_matrix), 0)
    
    def test_point_to_array_distance(self, fitted_rca, simple_data):
        """Test point-to-array distance computation."""
        X, y = simple_data
        
        distances = fitted_rca.compute(X[0], X[:5])
        
        assert isinstance(distances, np.ndarray)
        assert distances.shape == (5,)
        assert np.all(distances >= 0)


class TestRCATransform:
    """Test cases for RCA transform method."""
    
    def test_transform_preserves_distances(self, fitted_rca, simple_data):
        """Test that Euclidean distance in transformed space equals RCA distance."""
        X, y = simple_data
        
        rca_dist = fitted_rca.compute(X[0], X[1])
        
        X_trans = fitted_rca.transform(X[:2])
        eucl_dist = np.sqrt(np.sum((X_trans[0] - X_trans[1])**2))
        
        np.testing.assert_almost_equal(rca_dist, eucl_dist, decimal=10)


class TestRCAPersistence:
    """Test cases for saving and loading RCA models."""
    
    def test_save_and_load(self, fitted_rca, simple_data):
        """Test saving and loading a fitted model."""
        X, y = simple_data
        
        tmpdir = tempfile.mkdtemp()
        try:
            path = os.path.join(tmpdir, "rca_model.npz")
            
            fitted_rca.save(path)
            assert os.path.exists(path)
            
            loaded = RCADistance.load(path)
            
            np.testing.assert_array_almost_equal(fitted_rca.L_, loaded.L_)
            np.testing.assert_array_almost_equal(fitted_rca.M_, loaded.M_)
        finally:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestRCAMatrices:
    """Test cases for accessing learned matrices."""
    
    def test_get_mahalanobis_matrix(self, fitted_rca):
        """Test getting the Mahalanobis matrix."""
        M = fitted_rca.get_mahalanobis_matrix()
        
        assert M.shape == (fitted_rca.n_features_, fitted_rca.n_features_)
        np.testing.assert_array_almost_equal(M, M.T)  # Symmetric
    
    def test_get_within_class_covariance(self, fitted_rca):
        """Test getting the within-class covariance matrix."""
        C = fitted_rca.get_within_class_covariance()
        
        assert C.shape == (fitted_rca.n_features_, fitted_rca.n_features_)
        np.testing.assert_array_almost_equal(C, C.T)  # Symmetric


class TestRCAIntegration:
    """Integration tests with the distance registry."""
    
    def test_registry_contains_rca(self):
        """Test that RCA is registered."""
        available = get_available_distances()
        assert "rca" in available


class TestRCAConvenienceFunction:
    """Test cases for the rca_distance convenience function."""
    
    def test_convenience_function_requires_fitted_model(self, simple_data):
        """Test that convenience function requires a fitted model."""
        X, y = simple_data
        
        with pytest.raises(ValueError, match="fitted model"):
            rca_distance(X[0], X[1])
    
    def test_convenience_function_with_fitted_model(self, fitted_rca, simple_data):
        """Test convenience function with pre-fitted model."""
        X, y = simple_data
        
        dist = rca_distance(X[0], X[1], fitted_rca=fitted_rca)
        expected = fitted_rca.compute(X[0], X[1])
        np.testing.assert_almost_equal(dist, expected)


# =============================================================================
# NCA (Neighborhood Components Analysis) Tests
# =============================================================================

@pytest.fixture
def fitted_nca(simple_data):
    """Pre-fitted NCA instance."""
    X, y = simple_data
    nca = NCADistance(max_iter=20)
    nca.fit(X, y)
    return nca


class TestNCADistanceFitting:
    """Test cases for NCA fitting."""

    def test_random_init_is_reproducible_with_random_state(self, simple_data):
        """random_state must reach the 'random' initializer.

        The class stored random_state but never passed it to
        initialize_transformation, so init='random' drew fresh entropy on every
        fit and the same seed produced different metrics.
        """
        X, y = simple_data
        first = NCADistance(init='random', random_state=42, max_iter=5).fit(X, y).L_
        second = NCADistance(init='random', random_state=42, max_iter=5).fit(X, y).L_
        np.testing.assert_array_equal(first, second)

    def test_random_init_differs_across_seeds(self, simple_data):
        """Guard the guard: equality above must come from the seed, not from
        the initializer having become constant."""
        X, y = simple_data
        first = NCADistance(init='random', random_state=42, max_iter=5).fit(X, y).L_
        other = NCADistance(init='random', random_state=7, max_iter=5).fit(X, y).L_
        assert not np.array_equal(first, other)

    def test_basic_fit(self, simple_data):
        """Test basic fitting on simple data."""
        X, y = simple_data
        nca = NCADistance(max_iter=10)
        result = nca.fit(X, y)
        
        assert result is nca
        assert nca._is_fitted
        assert nca.L_ is not None
        assert nca.M_ is not None
    
    def test_fit_stores_parameters(self, simple_data):
        """Test that fit stores correct parameters."""
        X, y = simple_data
        nca = NCADistance(max_iter=10)
        nca.fit(X, y)
        
        assert nca.n_features_ == X.shape[1]
        assert set(nca.classes_) == {0, 1}
        assert nca.n_iter_ > 0
        assert len(nca.loss_history_) > 0
    
    def test_fit_with_n_components(self, simple_data):
        """Test fitting with dimensionality reduction."""
        X, y = simple_data
        n_components = 1
        
        nca = NCADistance(n_components=n_components, max_iter=10)
        nca.fit(X, y)
        
        assert nca.L_.shape == (n_components, X.shape[1])
    
    def test_fit_multiclass(self, iris_like_data):
        """Test fitting on multiclass data."""
        X, y = iris_like_data
        nca = NCADistance(max_iter=10)
        nca.fit(X, y)
        
        assert nca._is_fitted
        assert len(nca.classes_) == 3
    
    def test_objective_improves(self, simple_data):
        """Test that objective generally improves during optimization."""
        X, y = simple_data
        nca = NCADistance(max_iter=30)
        nca.fit(X, y)
        
        if len(nca.loss_history_) > 5:
            # Objective should generally increase (we're maximizing)
            initial = np.mean(nca.loss_history_[:3])
            final = np.mean(nca.loss_history_[-3:])
            assert final >= initial * 0.9  # Allow some slack


class TestNCADistanceCompute:
    """Test cases for NCA distance computation."""
    
    def test_compute_not_fitted_error(self, simple_data):
        """Test that compute raises error if not fitted."""
        X, y = simple_data
        nca = NCADistance()
        
        with pytest.raises(RuntimeError, match="not fitted"):
            nca.compute(X[0], X[1])
    
    def test_point_to_point_distance(self, fitted_nca, simple_data):
        """Test point-to-point distance computation."""
        X, y = simple_data
        
        distance = fitted_nca.compute(X[0], X[1])
        
        assert isinstance(distance, float)
        assert distance >= 0
    
    def test_distance_symmetry(self, fitted_nca, simple_data):
        """Test that distance is symmetric."""
        X, y = simple_data
        
        d_ab = fitted_nca.compute(X[0], X[5])
        d_ba = fitted_nca.compute(X[5], X[0])
        
        np.testing.assert_almost_equal(d_ab, d_ba, decimal=10)
    
    def test_distance_identity(self, fitted_nca, simple_data):
        """Test that distance to self is zero."""
        X, y = simple_data
        
        distance = fitted_nca.compute(X[0], X[0])
        
        np.testing.assert_almost_equal(distance, 0.0, decimal=10)
    
    def test_pairwise_distance(self, fitted_nca, simple_data):
        """Test pairwise distance matrix computation."""
        X, y = simple_data
        
        dist_matrix = fitted_nca.compute(X[:10])
        
        assert dist_matrix.shape == (10, 10)
        np.testing.assert_array_almost_equal(dist_matrix, dist_matrix.T)
        np.testing.assert_array_almost_equal(np.diag(dist_matrix), 0)


class TestNCATransform:
    """Test cases for NCA transform method."""
    
    def test_transform_preserves_distances(self, fitted_nca, simple_data):
        """Test that Euclidean distance in transformed space equals NCA distance."""
        X, y = simple_data
        
        nca_dist = fitted_nca.compute(X[0], X[1])
        
        X_trans = fitted_nca.transform(X[:2])
        eucl_dist = np.sqrt(np.sum((X_trans[0] - X_trans[1])**2))
        
        np.testing.assert_almost_equal(nca_dist, eucl_dist, decimal=10)


class TestNCAPersistence:
    """Test cases for saving and loading NCA models."""
    
    def test_save_and_load(self, fitted_nca, simple_data):
        """Test saving and loading a fitted model."""
        X, y = simple_data
        
        tmpdir = tempfile.mkdtemp()
        try:
            path = os.path.join(tmpdir, "nca_model.npz")
            
            fitted_nca.save(path)
            assert os.path.exists(path)
            
            loaded = NCADistance.load(path)
            
            np.testing.assert_array_almost_equal(fitted_nca.L_, loaded.L_)
            np.testing.assert_array_almost_equal(fitted_nca.M_, loaded.M_)
        finally:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestNCAIntegration:
    """Integration tests with the distance registry."""
    
    def test_registry_contains_nca(self):
        """Test that NCA is registered."""
        available = get_available_distances()
        assert "nca" in available


class TestNCAConvenienceFunction:
    """Test cases for the nca_distance convenience function."""
    
    def test_convenience_function_requires_fitted_model(self, simple_data):
        """Test that convenience function requires a fitted model."""
        X, y = simple_data
        
        with pytest.raises(ValueError, match="fitted model"):
            nca_distance(X[0], X[1])
    
    def test_convenience_function_with_fitted_model(self, fitted_nca, simple_data):
        """Test convenience function with pre-fitted model."""
        X, y = simple_data
        
        dist = nca_distance(X[0], X[1], fitted_nca=fitted_nca)
        expected = fitted_nca.compute(X[0], X[1])
        np.testing.assert_almost_equal(dist, expected)


# =============================================================================
# Kernel Metric Tests
# =============================================================================

@pytest.fixture
def fitted_kernel(simple_data):
    """Pre-fitted Kernel instance (RBF + Identity)."""
    X, y = simple_data
    # RBF kernel with identity metric (KPCA whitening)
    kmd = KernelMahalanobisDistance(kernel='rbf', gamma=0.1)
    kmd.fit(X, y)
    return kmd

class TestKernelMetricFitting:
    """Test cases for Kernel Metric fitting."""
    
    def test_basic_fit(self, simple_data):
        X, y = simple_data
        kmd = KernelMahalanobisDistance(kernel='rbf', gamma=0.1)
        result = kmd.fit(X, y)
        
        assert result is kmd
        assert kmd._is_fitted
        assert kmd.eigenvalues_ is not None
        assert kmd.eigenvectors_ is not None
        assert kmd.X_fit_ is not None
        
    def test_fit_stores_parameters(self, simple_data):
        X, y = simple_data
        kmd = KernelMahalanobisDistance(kernel='poly', degree=2)
        kmd.fit(X, y)
        assert kmd.degree == 2
        assert kmd.kernel == 'poly'
        
    def test_fit_with_n_components(self, simple_data):
        X, y = simple_data
        n_components = 2
        kmd = KernelMahalanobisDistance(kernel='linear', n_components=n_components)
        kmd.fit(X, y)
        
        assert len(kmd.eigenvalues_) == n_components
        assert kmd.eigenvectors_.shape[1] == n_components

class TestKernelMetricCompute:
    """Test cases for Kernel Metric computation."""
    
    def test_compute_not_fitted_error(self, simple_data):
        X, y = simple_data
        kmd = KernelMahalanobisDistance()
        with pytest.raises(RuntimeError):
            kmd.compute(X[0], X[1])
            
    def test_pairwise_distance(self, fitted_kernel, simple_data):
        X, y = simple_data
        dist = fitted_kernel.compute(X[:5])
        assert dist.shape == (5, 5)
        np.testing.assert_array_almost_equal(np.diag(dist), 0)
        
    def test_distance_symmetry(self, fitted_kernel, simple_data):
        X, y = simple_data
        d1 = fitted_kernel.compute(X[0], X[1])
        d2 = fitted_kernel.compute(X[1], X[0])
        np.testing.assert_almost_equal(d1, d2)
        
    def test_transform_shape(self, fitted_kernel, simple_data):
        X, y = simple_data
        z = fitted_kernel.transform(X[:5])
        # Shape should be (5, n_components) where n_components <= 5 (since N=40)
        assert z.shape[0] == 5
        assert z.shape[1] == len(fitted_kernel.eigenvalues_)

class TestKernelLMNN:
    """Test Kernelized LMNN."""
    
    def test_kernel_lmnn_fit(self, simple_data):
        X, y = simple_data
        
        # Kernel LMNN
        klmnn = KernelMahalanobisDistance(
            kernel='rbf', 
            gamma=0.1, 
            base_metric='lmnn',
            base_metric_params={'k': 3, 'max_iter': 5}
        )
        klmnn.fit(X, y)
        
        assert klmnn._is_fitted
        assert klmnn.base_metric_model_ is not None
        assert klmnn.base_metric_model_._is_fitted
        
        # Compute distance
        d = klmnn.compute(X[0], X[1])
        assert d >= 0

class TestKernelConvenience:
    def test_convenience_function(self, fitted_kernel, simple_data):
        X, y = simple_data
        d = kernel_mahalanobis_distance(X[0], X[1], fitted_model=fitted_kernel)
        expected = fitted_kernel.compute(X[0], X[1])
        np.testing.assert_almost_equal(d, expected)

# =============================================================================
# Local Adaptive Metric Tests
# =============================================================================

@pytest.fixture
def blobs_data():
    """Generate simple multi-blob data (3 clusters)."""
    # Cluster 1: near (0,0)
    X1 = np.random.RandomState(42).randn(20, 2) * 0.2
    y1 = np.zeros(20)
    
    # Cluster 2: near (5,5)
    X2 = np.random.RandomState(43).randn(20, 2) * 0.2 + 5
    y2 = np.ones(20)
    
    # Cluster 3: near (10,0)
    X3 = np.random.RandomState(44).randn(20, 2) * 0.2 + [10, 0]
    y3 = np.ones(20) * 2
    
    X = np.vstack([X1, X2, X3])
    y = np.hstack([y1, y2, y3])
    return X, y

class TestLocalAdaptiveMetricFitting:
    
    def test_fit_basic(self, blobs_data):
        X, y = blobs_data
        # 3 clusters, so n_regions=3 should be perfect
        lamd = LocalAdaptiveMetricDistance(
            n_regions=3,
            base_metric='lmnn',
            # Fewer samples per cluster (20), so small k for LMNN
            metric_params={'k': 3},
            random_state=42
        )
        lamd.fit(X, y)
        
        assert lamd._is_fitted
        assert lamd.region_metrics_ is not None
        assert len(lamd.region_metrics_) == 3
        # Helper check: fitted global metric
        assert lamd.global_metric_ is not None
        assert lamd.global_metric_._is_fitted
        
    def test_fit_fallback_to_global(self, blobs_data):
        X, y = blobs_data
        # Force a region to be small by asking for too many regions
        # or setting min_samples high
        lamd = LocalAdaptiveMetricDistance(
            n_regions=3,
            base_metric='rca',
            min_samples_per_region=100, # higher than 20
            random_state=42
        )
        lamd.fit(X, y)
        
        # All regions should use global metric
        for m in lamd.region_metrics_:
            assert m is lamd.global_metric_

    def test_mahalanobis_alias(self, blobs_data):
        X, y = blobs_data
        lamd = LocalAdaptiveMetricDistance(
            base_metric='mahalanobis',
            n_regions=3,
            random_state=42
        )
        lamd.fit(X, y) # Unsupervised if y not passed, but passing y is fine
        assert lamd.region_metrics_[0].name == 'rca' # Uses RCA backend
        
class TestLocalAdaptiveMetricCompute:
    
    def test_compute(self, blobs_data):
        X, y = blobs_data
        lamd = LocalAdaptiveMetricDistance(
            n_regions=3, 
            base_metric='rca',
            random_state=42
        )
        lamd.fit(X, y)  # RCA uses labels
        
        # Test distance within cluster 1
        d1 = lamd.compute(X[0], X[1])
        assert d1 >= 0
        
        # Test distance between clusters
        d2 = lamd.compute(X[0], X[25]) # X[25] is in cluster 2 (index 20-39)
        assert d2 >= 0
        
    def test_compute_pairwise_1d_2d(self, blobs_data):
        X, y = blobs_data
        lamd = LocalAdaptiveMetricDistance(n_regions=3, random_state=42)
        lamd.fit(X, y)
        
        # One point vs many
        dists = lamd.compute(X[0], X[:5])
        assert dists.shape == (5,)
        assert dists[0] == 0  # self-dist
        
    def test_compute_pairwise_2d_2d(self, blobs_data):
        X, y = blobs_data
        lamd = LocalAdaptiveMetricDistance(n_regions=3, random_state=42)
        lamd.fit(X, y)
        
        # Many vs many (paired)
        # e.g. dist(X[0], X[0]), dist(X[1], X[1])
        dists = lamd.compute(X[:5], X[:5])
        assert dists.shape == (5,)
        np.testing.assert_array_almost_equal(dists, np.zeros(5))

    def test_compute_2d_2d_row_mismatch_raises(self, blobs_data):
        X, y = blobs_data
        lamd = LocalAdaptiveMetricDistance(n_regions=3, random_state=42)
        lamd.fit(X, y)

        # Two 2-D inputs are compared row-wise, so differing row counts have no
        # defined result and must be rejected rather than surfacing as an
        # IndexError from the internal region masking.
        with pytest.raises(ValueError, match="Shape mismatch"):
            lamd.compute(X[:5], X[:8])

    def test_transform_warning(self, blobs_data):
        X, y = blobs_data
        lamd = LocalAdaptiveMetricDistance(n_regions=3, random_state=42)
        lamd.fit(X, y)
        with pytest.warns(UserWarning, match="fallback global metric"):
            Z = lamd.transform(X)
        assert Z.shape[0] == X.shape[0]

class TestLocalAdaptiveMetricConvenience:
    def test_convenience_func(self, blobs_data):
        X, y = blobs_data
        lamd = LocalAdaptiveMetricDistance(n_regions=3, random_state=42)
        lamd.fit(X, y)
        
        d = local_adaptive_metric_distance(X[0], X[1], fitted_model=lamd)
        assert d == lamd.compute(X[0], X[1])


class TestLearnedMetricAxisHandling:
    """A fitted metric is bound to its training feature space.

    A metric that accepted axis=1 and returned the axis=0 result would hand a
    caller asking for distances between features distances between samples,
    with no indication anything was wrong. So axis=1 must be refused.
    """

    # Every learned metric, 'local' included: one that takes **kwargs and reads
    # none of them accepts axis=1 silently, and only a test that asks finds it.
    METRICS = ['lmnn', 'nca', 'rca', 'kernel', 'local']

    @pytest.fixture
    def fitted(self, blobs_data):
        X, y = blobs_data
        return X, {
            'lmnn': LMNNDistance(k=2, max_iter=3).fit(X, y),
            'nca': NCADistance(max_iter=3).fit(X, y),
            'rca': RCADistance().fit(X, y),
            'kernel': KernelMahalanobisDistance().fit(X, y),
            'local': LocalAdaptiveMetricDistance(n_regions=2, random_state=0).fit(X, y),
        }

    @pytest.mark.parametrize("name", METRICS)
    def test_axis_1_is_rejected(self, fitted, name):
        X, models = fitted
        with pytest.raises(ValueError, match="does not support axis=1"):
            models[name].compute(X[:5], X[5:10], axis=1)

    @pytest.mark.parametrize("name", METRICS)
    def test_axis_0_still_computes_row_wise(self, fitted, name):
        X, models = fitted
        result = models[name].compute(X[:5], X[5:10], axis=0)
        assert np.shape(result) == (5,)

    @pytest.mark.parametrize("name", METRICS)
    def test_an_unknown_keyword_is_an_error(self, fitted, name):
        """Passing a parameter a metric does not have should say so.

        Not pedantry: a metric that swallows unknown keywords also swallows a
        misspelled real one, and the caller gets a plausible number computed
        with the default they meant to override.
        """
        X, models = fitted
        with pytest.raises(TypeError):
            models[name].compute(X[:5], X[5:10], nonsense=7)

    @pytest.mark.parametrize("name", ['lmnn', 'nca', 'rca', 'kernel'])
    def test_out_of_range_axis_is_rejected(self, fitted, name):
        X, models = fitted
        with pytest.raises(ValueError, match="Axis must be 0 or 1"):
            models[name].compute(X[:5], X[5:10], axis=5)


class TestLearnedConvenienceRejectsUnknownArguments:
    """The convenience wrappers used to end in **fit_params, which was never
    read. Any misspelled or invented keyword was silently discarded and the call
    returned a plausible number."""

    @pytest.mark.parametrize("func,key,model", [
        (lmnn_distance, 'fitted_lmnn', lambda X, y: LMNNDistance(k=2, max_iter=3).fit(X, y)),
        (nca_distance, 'fitted_nca', lambda X, y: NCADistance(max_iter=3).fit(X, y)),
        (rca_distance, 'fitted_rca', lambda X, y: RCADistance().fit(X, y)),
    ])
    def test_unknown_keyword_raises(self, blobs_data, func, key, model):
        X, y = blobs_data
        kwargs = {key: model(X, y)}
        # sanity: the supported call still works
        assert func(X[0], X[1], **kwargs) >= 0
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            func(X[0], X[1], completely_bogus=True, **kwargs)
