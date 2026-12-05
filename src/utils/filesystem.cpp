/** @file filesystem.cpp
 * @brief Natural filename ordering, frame selection and non-overwriting copy/link.
 */

#include "filesystem.h"
#include <algorithm>
#include <set>

namespace ptafdeploy::utils
{
    bool IsPathBeforeInNaturalOrder(const fs::path& left, const fs::path& right)
    {
        const std::string a = left.string();
        const std::string b = right.string();
        size_t i = 0, j = 0;
        auto digit = [](char c) { return c >= '0' && c <= '9'; };
        while (i < a.size() && j < b.size())
        {
            if (digit(a[i]) && digit(b[j]))
            {
                size_t ae = i, be = j;
                while (ae < a.size() && digit(a[ae]))
                    ++ae;
                while (be < b.size() && digit(b[be]))
                    ++be;
                while (i < ae && a[i] == '0')
                    ++i;
                while (j < be && b[j] == '0')
                    ++j;
                if (ae - i != be - j)
                    return ae - i < be - j;
                const int comparison = a.compare(i, ae - i, b, j, be - j);
                if (comparison != 0)
                    return comparison < 0;
                i = ae;
                j = be;
            }
            else
            {
                if (a[i] != b[j])
                    return static_cast<unsigned char>(a[i]) < static_cast<unsigned char>(b[j]);
                ++i;
                ++j;
            }
        }
        if (i != a.size() || j != b.size())
            return i == a.size();
        return a < b;
    }

    std::vector<fs::path> SelectFramePaths(const fs::path& input)
    {
        if (fs::is_regular_file(input))
            return {input};
        if (!fs::is_directory(input))
            throw std::invalid_argument("Missing input: " + input.string());
        std::vector<fs::path> frames;
        for (const auto& entry : fs::directory_iterator(input))
        {
            auto ext = entry.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(),
                           [](unsigned char c) {
                               return c >= 'A' && c <= 'Z' ? static_cast<char>(c + ('a' - 'A'))
                                                           : char(c);
                           });
            if (entry.is_regular_file() && (ext == ".png" || ext == ".jpg" || ext == ".jpeg" ||
                                            ext == ".bmp" || ext == ".tif" || ext == ".tiff"))
                frames.push_back(entry.path());
        }
        // Paths of one directory share their prefix, so this orders their file names.
        std::sort(frames.begin(), frames.end(), IsPathBeforeInNaturalOrder);
        if (frames.empty())
            throw std::invalid_argument("No supported images: " + input.string());
        return frames;
    }

    void CopyOrLinkFiles(std::span<const std::filesystem::path> source_paths,
                         const std::filesystem::path& destination_directory, EFileCreationMode creation_mode)
    {
        namespace fs = std::filesystem;

        if (source_paths.empty())
            throw std::invalid_argument("Cannot copy or link an empty file list");
        if (creation_mode != EFileCreationMode::symlink && creation_mode != EFileCreationMode::copy)
            throw std::invalid_argument("Unknown file creation mode");
        if (fs::exists(destination_directory) &&
            (!fs::is_directory(destination_directory) || !fs::is_empty(destination_directory)))
            throw std::invalid_argument("File destination must be new or empty");

        // Validate the complete list before creating any destination entries.
        std::set<fs::path> source_filenames;
        for (const auto& source_path : source_paths)
        {
            if (!fs::is_regular_file(source_path))
                throw std::invalid_argument("Not a regular input: " + source_path.string());
            if (!source_filenames.insert(source_path.filename()).second)
                throw std::invalid_argument("Duplicate input basename: " +
                                            source_path.filename().string());
        }

        // Create each copy or absolute link without overwriting an existing entry.
        fs::create_directories(destination_directory);
        for (const auto& source_path : source_paths)
        {
            const auto destination_path = destination_directory / source_path.filename();
            if (creation_mode == EFileCreationMode::symlink)
                fs::create_symlink(fs::absolute(source_path), destination_path);
            else
                fs::copy_file(source_path, destination_path, fs::copy_options::none);
        }
    }
} // namespace ptafdeploy::utils
