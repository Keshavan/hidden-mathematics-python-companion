import unittest
from chapter01_expanded import dot_cosine, solve_example, pca_variance_share, discounted_return, reflection_demo
class TestChapter01(unittest.TestCase):
    def test_dot_cosine_a(self): self.assertEqual(dot_cosine([3,4],[4,3]), (24.0, 0.96))
    def test_dot_cosine_b(self): self.assertEqual(dot_cosine([3,4],[1,0]), (3.0, 0.6))
    def test_scale_invariance(self): self.assertEqual(dot_cosine([3,4],[8,6])[1], 0.96)
    def test_solve(self): self.assertEqual(solve_example().tolist(), [3.0, 2.0])
    def test_pca_share(self): self.assertAlmostEqual(pca_variance_share([4,2]), 0.8)
    def test_return(self): self.assertAlmostEqual(discounted_return([10,0,20],0.9), 26.2)
    def test_reflection(self): self.assertEqual(reflection_demo()[0], 24)
if __name__ == "__main__": unittest.main()
