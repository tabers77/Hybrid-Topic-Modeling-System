# Contributing to AI-Powered Safety Notification Classifier

Thank you for your interest in contributing! This document provides guidelines for contributing to this project.

## How to Contribute

### Reporting Issues

If you find a bug or have a suggestion:

1. Check if the issue already exists in the [Issues](../../issues) section
2. If not, create a new issue with:
   - Clear title and description
   - Steps to reproduce (for bugs)
   - Expected vs actual behavior
   - Your environment (OS, Python version, etc.)

### Suggesting Enhancements

We welcome ideas for new features:

1. Open an issue with the tag `enhancement`
2. Describe the feature and its use case
3. Explain why it would be valuable
4. Include examples if possible

### Pull Requests

1. **Fork the repository**
   ```bash
   git clone https://github.com/yourusername/adb-smart-for-safety.git
   cd adb-smart-for-safety
   ```

2. **Create a feature branch**
   ```bash
   git checkout -b feature/YourFeatureName
   ```

3. **Make your changes**
   - Follow the existing code style
   - Add tests for new functionality
   - Update documentation as needed

4. **Test your changes**
   ```bash
   pytest tests.py
   ```

5. **Commit your changes**
   ```bash
   git add .
   git commit -m "Add: Brief description of your changes"
   ```

6. **Push to your fork**
   ```bash
   git push origin feature/YourFeatureName
   ```

7. **Open a Pull Request**
   - Provide a clear description of changes
   - Reference any related issues
   - Ensure all tests pass

## Code Style Guidelines

### Python Style
- Follow PEP 8 guidelines
- Use meaningful variable and function names
- Add docstrings to all functions and classes
- Keep functions focused and concise

### Example Docstring Format
```python
def function_name(param1: str, param2: int) -> bool:
    """
    Brief description of what the function does.
    
    Args:
        param1: Description of param1
        param2: Description of param2
        
    Returns:
        Description of return value
        
    Raises:
        ValueError: When validation fails
    """
    pass
```

### Commit Message Format
```
Type: Brief description (50 chars max)

Detailed explanation if needed (wrap at 72 chars)

- Bullet points for multiple changes
- Reference issues: Fixes #123
```

Types:
- `Add`: New feature or functionality
- `Fix`: Bug fix
- `Update`: Modification to existing feature
- `Refactor`: Code restructuring
- `Docs`: Documentation changes
- `Test`: Test additions or modifications

## Development Setup

```bash
# Install development dependencies
pip install -r requirements.txt
pip install pytest flake8 black mypy

# Run tests
pytest tests.py -v

# Run linter
flake8 . --max-line-length=120

# Format code
black . --line-length=120
```

## Areas for Contribution

We especially welcome contributions in these areas:

### 🚀 High Priority
- [ ] Improve preprocessing pipeline efficiency
- [ ] Add more comprehensive unit tests
- [ ] Implement cross-validation for model evaluation
- [ ] Create interactive visualizations (Plotly/Dash)
- [ ] Add API endpoint for real-time classification

### 🎨 Medium Priority
- [ ] Expand data generator with more scenarios
- [ ] Add support for additional languages
- [ ] Implement model explainability (LIME/SHAP)
- [ ] Create Jupyter notebook tutorials
- [ ] Improve documentation with more examples

### 💡 Nice to Have
- [ ] Docker containerization
- [ ] CI/CD pipeline setup
- [ ] Performance benchmarking suite
- [ ] Web-based demo application
- [ ] Additional model implementations

## Questions?

Feel free to:
- Open an issue with the tag `question`
- Start a discussion in the Discussions tab
- Review existing documentation and examples

## License

By contributing, you agree that your contributions will be licensed under the same MIT License that covers this project.

---

Thank you for helping improve this project! 🙏
