import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { createBrowserRouter, Link, RouterProvider } from 'react-router'
import App from './App'
import ChannelPage from './pages/Channel'
import './index.css'
import Connections from './pages/Connections'
import Dashboard from './pages/Dashboard'
import NewVideo from './pages/NewVideo'
import LyricCode from './pages/LyricCode'
import Settings from './pages/Settings'
import VideoPage from './pages/VideoPage'
import WordArt from './pages/WordArt'

const router = createBrowserRouter([{
  element: <App />,
  errorElement: <p className="p-8">This page hit a problem. <a className="text-accent underline" href="/">Start over</a></p>,
  children: [
    { index: true, element: <Dashboard /> },
    { path: 'new', element: <NewVideo /> },
    { path: 'words', element: <WordArt /> },
    { path: 'lyric-code', element: <LyricCode /> },
    { path: 'channel', element: <ChannelPage /> },
    { path: 'videos/:id', element: <VideoPage /> },
    { path: 'connections', element: <Connections /> },
    { path: 'settings', element: <Settings /> },
    { path: '*', element: <p>Nothing here. <Link className="text-accent underline" to="/">Back to the videos</Link></p> },
  ],
}])

createRoot(document.getElementById('root')!).render(<StrictMode><RouterProvider router={router} /></StrictMode>)
