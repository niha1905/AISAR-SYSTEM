#!/usr/bin/env python
"""
VideoAnalytics - Flask Application Entry Point
Runs the Flask-based web server with real-time video streaming
"""

import sys
import os

# Add src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src', 'web'))

from app import app

if __name__ == '__main__':
    print("=" * 60)
    print("VideoAnalytics - Flask Server")
    print("=" * 60)
    print("\nStarting Flask development server...")
    print("Access the application at: http://localhost:5000")
    print("\nPress Ctrl+C to stop the server\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
