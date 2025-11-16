#!/usr/bin/env node
"""
VideoAnalytics - Express.js Application Entry Point
Runs the Express server with Socket.IO real-time communication
"""

const path = require('path');
process.chdir(path.join(__dirname, 'src', 'web'));

const app = require('./server');
